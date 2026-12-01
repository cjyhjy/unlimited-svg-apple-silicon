"""Run local image-to-SVG inference, save raw output and independently score the SVG."""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import threading
import time
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from .memory import lifetime_footprint
from .common import CONTEXT, extract, pixels, prepare, prompt


class Native:
    def __init__(self, root, precision):
        import mlx.core as mx
        from .native import load

        if not mx.metal.is_available():
            raise RuntimeError("Metal device unavailable")
        mx.set_default_device(mx.gpu)
        self.mx = mx
        self.model, self.dtype = load(root, precision)
        self.concat_cache = False
        self.pipeline = False
        self.device = "mlx"
        self.gpu_bytes = mx.get_active_memory

    def encode(self, data):
        return self.model.encode(self.mx.array(data[None]).astype(self.dtype))

    def prefill(self, ids, features):
        if self.concat_cache:
            from .optimizations import ConcatenatingCache

            self.cache = [ConcatenatingCache() for _ in self.model.language.layers]
        else:
            self.cache = self.model.language.make_cache()
        return self.model.prefill(self.mx.array([ids]), features, self.cache)

    def step(self, token):
        return self.model.step(token, self.cache)

    def sync_features(self, features):
        self.mx.eval(features)

    def choose(self, logits):
        token = self.mx.argmax(logits, axis=-1)
        self.mx.async_eval(token)
        return token


class GPUPeak:
    def __init__(self, read):
        self.read = read
        self.peak = 0
        self.stop = threading.Event()

    def sample(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, self.read())
            self.stop.wait(0.025)

    def __enter__(self):
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def render_score(svg, image, output):
    import resvg_py

    image_ref = prepare(image).resize((256, 256), Image.Resampling.LANCZOS)
    data = resvg_py.svg_to_bytes(svg_string=svg, width=512, height=512)
    with Image.open(io.BytesIO(data)) as rendered:
        rgba = rendered.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        rgb.save(output)
        a = np.asarray(image_ref, dtype=np.float32) / 255
        b = (
            np.asarray(
                rgb.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32
            )
            / 255
        )
    return float(1 - np.abs(a - b).mean())


def generate(
    backend, tok, ids, image, limit, output, stream=False, stress=False, probe=None
):
    if not 1 <= limit <= CONTEXT - len(ids):
        raise ValueError("Generation budget exceeds available context or is empty")
    output.mkdir(parents=True, exist_ok=True)
    is_mlx = backend.device == "mlx"
    if is_mlx:
        backend.mx.reset_peak_memory()
    tic = time.perf_counter()
    data = pixels(image)
    t0 = time.perf_counter()
    feats = backend.encode(data)
    backend.sync_features(feats)
    t1 = time.perf_counter()
    logits = backend.prefill(ids, feats)
    token = backend.choose(logits)
    value = int(token.item())
    first = time.perf_counter()
    if probe:
        if is_mlx:
            arr = lambda x: np.array(x.astype(backend.mx.float32))
        else:
            arr = lambda x: x.detach().float().cpu().numpy()
        np.savez_compressed(probe, features=arr(feats), logits=arr(logits))
    generated = []
    pending = []
    tail = ""
    reason = "limit"
    first_close = first_eos = None
    milestones = {}
    decode_start = time.perf_counter()
    for count in range(1, limit + 1):
        queued = None
        if getattr(backend, "pipeline", False) and count < limit:
            queued = backend.choose(backend.step(token))
        if value is None:
            value = int(token.item())
        if value == 1:
            if first_eos is None:
                first_eos = count
            if not stress:
                reason = "eos"
                break
        generated.append(value)
        pending.append(value)
        delta = tok.decode(pending, skip_special_tokens=False)
        if not delta.endswith("\ufffd"):
            if stream:
                print(delta, end="", flush=True)
            pending.clear()
            tail = (tail + delta)[-256:]
            if "</svg>" in tail and first_close is None:
                first_close = count
                if not stress:
                    reason = "svg_close"
                    break
        if count in (1024, 4096, 10000, 30000):
            milestones[str(count)] = time.perf_counter() - tic
            print(
                f"{Path(image).name}: {count} tokens in {milestones[str(count)]:.2f}s",
                file=sys.stderr,
                flush=True,
            )
        if count < limit:
            token = (
                queued if queued is not None else backend.choose(backend.step(token))
            )
            value = None if getattr(backend, "pipeline", False) else int(token.item())
    if is_mlx:
        backend.mx.synchronize()
    end = time.perf_counter()
    raw = tok.decode(generated, skip_special_tokens=False)
    if stream and pending:
        print(tok.decode(pending, skip_special_tokens=False), end="", flush=True)
    (output / "raw.txt").write_text(raw)
    (output / "tokens.json").write_text(json.dumps(generated))
    valid = rendered = False
    complete = "<svg" in raw and "</svg>" in raw
    score = None
    svg_ready = None
    err = None
    try:
        svg = extract(raw)
        if svg is not None:
            valid = True
            (output / "output.svg").write_text(svg)
            svg_ready = time.perf_counter() - tic
            score = render_score(svg, image, output / "render.png")
            rendered = True
    except (ET.ParseError, ValueError, RuntimeError, OSError) as e:
        err = str(e)
    return dict(
        image=Path(image).name,
        device=backend.device,
        prompt_tokens=len(ids),
        tokens=len(generated),
        limit=limit,
        stress=stress,
        stop=reason,
        first_svg_close_token=first_close,
        first_eos_token=first_eos,
        preprocess_s=t0 - tic,
        vision_s=t1 - t0,
        prefill_s=first - t1,
        ttft_s=first - tic,
        prefill_tps=len(ids) / (first - t1),
        decode_tps=max(0, len(generated) - 1) / max(1e-9, end - decode_start),
        generation_s=end - tic,
        image_to_svg_file_s=svg_ready,
        end_to_end_s=time.perf_counter() - tic,
        complete=complete,
        xml_valid=valid,
        rendered=rendered,
        rgb_similarity=score,
        validation_error=err,
        milestones_s=milestones,
        gpu_allocator_peak_bytes=backend.mx.get_peak_memory() if is_mlx else None,
        process_lifetime_rss_peak_bytes=resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--model", default="models/official", type=Path)
    p.add_argument(
        "--device", choices=("mlx", "mps", "cpu", "cuda", "auto"), default="mlx"
    )
    p.add_argument(
        "--precision",
        choices=("bf16", "fp16", "fp32", "int8", "int4", "int4-experts"),
        default="bf16",
    )
    p.add_argument("--max-tokens", type=int, default=30000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stream", action="store_true")
    p.add_argument(
        "--record-failures",
        action="store_true",
        help="Benchmark mode: record invalid outputs without failing the command",
    )
    p.add_argument(
        "--probe",
        action="store_true",
        help="Save visual features and first-token logits",
    )
    p.add_argument(
        "--stress",
        action="store_true",
        help="Continue past EOS/close for sustained decode capacity only",
    )
    p.add_argument(
        "--cache-mib", type=int, help="Cap unused MLX allocator cache in MiB"
    )
    p.add_argument(
        "--pipeline",
        action="store_true",
        help="Overlap next Metal decode with host token consumption",
    )
    p.add_argument(
        "--compile-glu",
        action="store_true",
        help="Fuse expert SwiGLU activation with mx.compile",
    )
    p.add_argument(
        "--simple-moe",
        action="store_true",
        help="Disable grouped expert prefill for comparison",
    )
    p.add_argument(
        "--concat-cache",
        action="store_true",
        help="Use reference concatenation in place of block-growing cache",
    )
    a = p.parse_args()
    if a.device != "mlx" and (
        a.pipeline
        or a.compile_glu
        or a.simple_moe
        or a.concat_cache
        or a.cache_mib is not None
    ):
        p.error("MLX optimization options require --device mlx")
    if a.device == "mlx" and a.precision == "fp32":
        p.error("Use bf16, fp16, int8 or int4 on MLX")
    if a.device != "mlx" and a.precision.startswith("int"):
        p.error("INT8/INT4 conversion requires MLX")
    if a.cache_mib is not None:
        if a.cache_mib < 0:
            p.error("--cache-mib must be nonnegative")
        import mlx.core as mx

        mx.set_cache_limit(a.cache_mib * (1 << 20))
    load_start = time.perf_counter()
    if a.device == "mlx":
        backend = Native(a.model, a.precision)
        from .optimizations import apply

        apply(backend.model, a.compile_glu, a.simple_moe)
        backend.concat_cache = a.concat_cache
        backend.pipeline = a.pipeline
        guard = contextlib.nullcontext()
        context = "MLX Metal; CPU PIL/Rust tokenizer and output handling"
    else:
        import torch
        from .torch_backend import TorchModel

        backend = TorchModel(a.model, a.device, a.precision)
        guard = torch.inference_mode()
        backend.sync_features = lambda _: backend.sync()
        backend.choose = lambda scores: scores.argmax(dim=-1)
        backend.gpu_bytes = (
            torch.mps.driver_allocated_memory
            if backend.device == "mps"
            else torch.cuda.memory_allocated
            if backend.device == "cuda"
            else lambda: 0
        )
        context = f"PyTorch {backend.device}; official MoE counts on CPU; MPS fallback env={os.getenv('PYTORCH_ENABLE_MPS_FALLBACK', '0')}"
    tok, ids = prompt(a.model)
    load_s = time.perf_counter() - load_start
    failed = []
    a.out.mkdir(parents=True, exist_ok=True)
    with guard:
        for image in a.images:
            out = a.out / image.stem
            if out.exists() and any(out.iterdir()):
                raise FileExistsError(f"Choose a fresh output directory: {out}")
            with tempfile.TemporaryDirectory(
                dir=a.out, prefix=".inference-"
            ) as staging:
                temporary = Path(staging)
                with GPUPeak(backend.gpu_bytes) as gpu:
                    record = generate(
                        backend,
                        tok,
                        ids,
                        image,
                        a.max_tokens,
                        temporary,
                        a.stream,
                        a.stress,
                        temporary / "probe.npz" if a.probe else None,
                    )
                record.update(
                    load_s=load_s,
                    precision=a.precision,
                    gpu_sampled_peak_bytes=gpu.peak,
                    process_lifetime_footprint_peak_bytes=lifetime_footprint(),
                    optimizations={
                        k: getattr(a, k)
                        for k in (
                            "pipeline",
                            "compile_glu",
                            "simple_moe",
                            "concat_cache",
                            "cache_mib",
                        )
                    },
                    backend_notes=context,
                    torch_imported="torch" in sys.modules,
                )
                (temporary / "metrics.json").write_text(json.dumps(record, indent=2))
                temporary.rename(out)
            if not record["rendered"]:
                failed.append(str(out / "raw.txt"))
            print(
                json.dumps(record),
                file=sys.stderr if a.stream else sys.stdout,
                flush=True,
            )
    if failed and not a.record_failures:
        raise SystemExit("SVG validation failed. Raw outputs: " + ", ".join(failed))


if __name__ == "__main__":
    main()
