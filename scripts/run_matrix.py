"""Run requested experiments sequentially so the GPU has one benchmark client."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "benchmarks/fixtures"
env = dict(
    os.environ,
    HF_HOME=str(ROOT / ".cache/hf"),
    PYTORCH_ENABLE_MPS_FALLBACK="0",
    TOKENIZERS_PARALLELISM="false",
    PYTHONUNBUFFERED="1",
)


def run(device, precision, images, out, *extra, model=None):
    python = ROOT / (".venv-native" if device == "mlx" else ".venv-mps") / "bin/python"
    dest = ROOT / "runs" / out
    pending = [
        str(FIX / (im + ".png"))
        for im in images
        if not (dest / im / "metrics.json").exists()
    ]
    if not pending:
        return
    cmd = [
        str(python),
        "-m",
        "unlimited_svg.run",
        *pending,
        "--out",
        str(dest),
        "--device",
        device,
        "--precision",
        precision,
        *extra,
    ]
    if model:
        cmd += ["--model", str(model)]
    cmd.append("--record-failures")
    subprocess.run(cmd, env=env, check=True, cwd=ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "precision",
            "quantization",
            "optimization",
            "long",
            "mps",
            "cpu",
            "mixed",
            "contributions",
            "profile",
            "profile-bf16",
            "verification",
            "long-natural",
            "reference",
            "ocr",
        ],
    )
    stage = p.parse_args().stage
    import fcntl

    lockfile = ROOT / ".cache/gpu-benchmark.lock"
    lockfile.parent.mkdir(exist_ok=True)
    with lockfile.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        execute(stage)


def execute(stage):
    cases = [
        "geometry",
        "logo",
        "text",
        "architecture",
        "flow",
        "interface",
        "chart",
        "natural",
    ]
    if stage == "ocr":
        binary = ROOT / ".cache/read_text"
        subprocess.run(
            [
                "swiftc",
                "-module-cache-path",
                str(ROOT / ".cache/swift-modules"),
                "benchmarks/read_text.swift",
                "-o",
                str(binary),
            ],
            cwd=ROOT,
            check=True,
        )
        groups = [
            "mlx-bf16",
            "mlx-fp16",
            "mps-bf16",
            "native-int8",
            "native-int4",
            "native-int4-experts",
            "profile-int8",
        ]
        inputs = ["benchmarks/fixtures/text.png"] + [
            f"runs/{g}/text/render.png" for g in groups
        ]
        payload = subprocess.check_output([str(binary), *inputs], cwd=ROOT)
        if set(json.loads(payload)) != set(inputs):
            raise ValueError("Incomplete OCR result")
        (ROOT / "benchmarks/research/text_ocr.json").write_bytes(payload + b"\n")
    if stage == "reference":
        for device, precision in (("mlx", "bf16"), ("mlx", "int8"), ("mps", "bf16")):
            dest = ROOT / "runs" / f"reference-{device}-{precision}"
            if (dest / "logo/metrics.json").exists():
                continue
            extra = ["--cache-mib", "512", "--pipeline"] if device == "mlx" else []
            if precision == "int8":
                extra.extend(["--model", str(ROOT / "models/native-int8")])
            python = (
                ROOT
                / (".venv-native" if device == "mlx" else ".venv-mps")
                / "bin/python"
            )
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "unlimited_svg.run",
                    str(ROOT / "benchmarks/reference/logo.png"),
                    "--out",
                    str(dest),
                    "--device",
                    device,
                    "--precision",
                    precision,
                    "--record-failures",
                    *extra,
                ],
                env=env,
                cwd=ROOT,
                check=True,
            )
    if stage == "long-natural":
        for label in ("photo-mirror", "photo-contrast"):
            dest = ROOT / "runs/long-natural"
            record = dest / label / "metrics.json"
            if not record.exists():
                subprocess.run(
                    [
                        str(ROOT / ".venv-native/bin/python"),
                        "-m",
                        "unlimited_svg.run",
                        str(ROOT / "benchmarks/long" / (label + ".png")),
                        "--out",
                        str(dest),
                        "--pipeline",
                        "--cache-mib",
                        "512",
                        "--record-failures",
                    ],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )
            row = json.loads(record.read_text())
            if row["rendered"] and row["tokens"] >= 27000:
                break
    if stage == "profile":
        run(
            "mlx",
            "int8",
            cases,
            "profile-int8",
            "--pipeline",
            "--cache-mib",
            "512",
            model=ROOT / "models/native-int8",
        )
    if stage == "profile-bf16":
        run(
            "mlx",
            "bf16",
            cases,
            "profile-bf16",
            "--pipeline",
            "--cache-mib",
            "512",
            model=ROOT / "models/native-bf16",
        )
    if stage == "verification":
        subprocess.run(
            [str(ROOT / ".venv-native/bin/python"), "-m", "pytest", "-q"],
            cwd=ROOT,
            env=dict(env, SVG_INTEGRATION="1"),
            check=True,
        )
        subprocess.run(
            [str(ROOT / ".venv-mps/bin/python"), "-m", "pytest", "-q"],
            cwd=ROOT,
            env=env,
            check=True,
        )
    if stage == "mixed":
        for precision in ["int4-experts", "fp16"]:
            target = ROOT / "models" / ("native-" + precision)
            if not target.exists():
                subprocess.run(
                    [
                        str(ROOT / ".venv-native/bin/python"),
                        "-m",
                        "unlimited_svg.convert",
                        "models/official",
                        str(target),
                        "--precision",
                        precision,
                    ],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )
            run(
                "mlx",
                precision,
                cases if precision == "int4-experts" else ["geometry"],
                "native-" + precision,
                model=target,
            )
    if stage == "contributions":
        subprocess.run(
            [sys.executable, "scripts/upstream_check.py"], cwd=ROOT, env=env, check=True
        )
    if stage == "precision":
        for backend in ("mlx", "mps"):
            run(backend, "bf16", ["geometry"], backend + "-probe", "--probe")
        run("mlx", "bf16", cases, "mlx-bf16")
        run("mlx", "fp16", cases, "mlx-fp16")
        run("mps", "fp16", ["geometry"], "mps-fp16")
    if stage == "mps":
        run("mps", "bf16", cases, "mps-bf16")
        normal = json.loads((ROOT / "runs/mps-bf16/natural/metrics.json").read_text())
        if normal["tokens"] < 30000:
            run(
                "mps",
                "bf16",
                ["natural"],
                "mps-long-capacity",
                "--stress",
                "--max-tokens",
                "30000",
            )
    if stage == "cpu":
        run("cpu", "bf16", ["geometry"], "cpu-bf16", "--probe")
    if stage == "quantization":
        for precision in ["bf16", "int8", "int4"]:
            model = ROOT / "models" / ("native-" + precision)
            if not model.exists():
                subprocess.run(
                    [
                        str(ROOT / ".venv-native/bin/python"),
                        "-m",
                        "unlimited_svg.convert",
                        "models/official",
                        str(model),
                        "--precision",
                        precision,
                    ],
                    env=env,
                    check=True,
                    cwd=ROOT,
                )
            subset = ["geometry"] if precision == "bf16" else cases
            run("mlx", precision, subset, "native-" + precision, model=model)
    if stage == "optimization":
        for label, flags in [
            ("control", []),
            ("ungrouped", ["--simple-moe"]),
            ("concat", ["--concat-cache"]),
            ("compiled", ["--compile-glu"]),
            ("pipeline", ["--pipeline"]),
        ]:
            run("mlx", "bf16", ["geometry", "text", "chart"], "ab-" + label, *flags)
        run("mlx", "bf16", ["natural"], "ab-bounded", "--cache-mib", "512")
    if stage == "long":
        folder = ROOT / "runs/long-gallery"
        if not (folder / "gallery/metrics.json").exists():
            subprocess.run(
                [
                    str(ROOT / ".venv-native/bin/python"),
                    "-m",
                    "unlimited_svg.run",
                    "benchmarks/long/gallery.png",
                    "--record-failures",
                    "--out",
                    str(folder),
                    "--max-tokens",
                    "30000",
                    "--pipeline",
                    "--cache-mib",
                    "512",
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )
        run(
            "mlx",
            "bf16",
            ["natural"],
            "long-capacity",
            "--stress",
            "--max-tokens",
            "30000",
            "--pipeline",
            "--cache-mib",
            "512",
        )


if __name__ == "__main__":
    main()
