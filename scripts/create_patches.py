"""Produce both local contribution diffs, preserving their distinct base revisions."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def diff(base, files, output):
    # Diff against a temporary index so untracked draft files are included.
    import tempfile, os

    with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        subprocess.run(["git", "read-tree", "HEAD"], cwd=base, env=env, check=True)
        subprocess.run(["git", "add", "--", *files], cwd=base, env=env, check=True)
        patch = subprocess.check_output(
            ["git", "diff", "--cached", "--binary"], cwd=base, env=env
        )
    output.write_bytes(patch)


def baidu():
    root = ROOT / "upstream/Unlimited-SVG"
    code = (
        (ROOT / "unlimited_svg/torch_backend.py")
        .read_text()
        .replace(
            "from .common import SHARD, VISION_TOKENS",
            'SHARD="model-00001-of-000001.safetensors"\nVISION_TOKENS=1057',
        )
    )
    # Keep this upstream example independent of the MLX package and benchmark dependencies.
    common = (ROOT / "unlimited_svg/common.py").read_text()
    core = common[common.index("def prepare(") :]
    example = (
        """
import argparse
import re
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer
"""
        + core
        + """

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Generate SVG from one local image")
    parser.add_argument("model", type=Path, help="Reviewed local HF snapshot")
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-tokens", type=int, default=30000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer, ids = prompt(args.model)
    if not 1 <= args.max_tokens <= 32768 - len(ids):
        parser.error("token budget exceeds available context")
    if args.output.exists():
        parser.error("output file exists")
    model = TorchModel(args.model, args.device, args.precision)
    feats = model.encode(pixels(args.image))
    logits = model.prefill(ids, feats)
    result = []
    for i in range(args.max_tokens):
        token = logits.argmax(dim=-1)
        token_id = int(token.item())
        if token_id == 1:
            break
        result.append(token_id)
        if "</svg>" in tokenizer.decode(result[-8:]):
            break
        if i+1 < args.max_tokens:
            logits = model.step(token)
    svg = extract(tokenizer.decode(result, skip_special_tokens=False))
    if svg is None:
        raise RuntimeError("Incomplete SVG within token budget")
    args.output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
"""
    )
    (root / "infer_portable.py").write_text(code + example)
    (root / "MACOS.md").write_text("""# Local PyTorch inference on Apple Silicon

Use an isolated Python 3.11 environment and install torch, torchvision, transformers==4.46.3, accelerate, einops, addict, easydict, safetensors, pillow and numpy. Download baidu/Unlimited-SVG at b639846504cd82058351bd2db65da17c4a848b6c to a local directory. The loader verifies the five Python files before importing them.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python infer_portable.py ./model image.png --device mps --output output.svg
```

The script uses the 2048 global view, original prompt and greedy decoding. MPS interpolation and query-chunked SAM run on Metal. PIL, tokenizer and the official MoE expert-count dispatch use the host. CPU and CUDA can be selected through the same entry point.
""")
    diff(
        root,
        ["infer_portable.py", "MACOS.md"],
        ROOT / "contributions/baidu-macos.patch",
    )


def vlm():
    root = ROOT / "upstream/mlx-vlm-pr2868"
    proc = root / "mlx_vlm/models/unlimited_svg"
    proc.mkdir(exist_ok=True)
    (
        proc / "__init__.py"
    ).write_text("""from ..deepseekocr import LanguageModel, MLPConfig, ModelConfig, ProjectorConfig, TextConfig, VisionConfig, VisionModel
from ..deepseekocr import Model as DeepseekOCRModel
from .processing import UnlimitedSVGProcessor


class Model(DeepseekOCRModel):
    def __init__(self, config):
        config.text_config.fp32_router = True
        super().__init__(config)
""")
    (
        proc / "processing.py"
    ).write_text('''"""The released Unlimited-SVG single-global-view processor."""
from PIL import Image, ImageOps
from ..base import install_auto_processor_patch
from ..deepseekocr.processing_deepseekocr import DeepseekOCRProcessor


class UnlimitedSVGProcessor(DeepseekOCRProcessor):
    @staticmethod
    def prepare_source_image(image):
        from ...utils import load_image
        if isinstance(image, Image.Image) and image.mode == "RGB":
            return ImageOps.exif_transpose(image)
        rgba = load_image(image, mode="RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        return rgb

    def __call__(self, *, images=None, text="<image> SVG:", image_size=2048,
                 base_size=2048, cropping=False, **kwargs):
        if images is not None:
            images = [self.prepare_source_image(im) for im in images]
        return super().__call__(images=images, text=text, image_size=image_size,
                                base_size=base_size, cropping=cropping, **kwargs)


install_auto_processor_patch("unlimited_svg", UnlimitedSVGProcessor)
''')
    language = root / "mlx_vlm/models/deepseekocr/language.py"
    src = subprocess.check_output(
        ["git", "show", "HEAD:mlx_vlm/models/deepseekocr/language.py"],
        cwd=root,
        text=True,
    )
    src = src.replace(
        "        gates = x @ self.weight.T",
        """        if getattr(self.config, "fp32_router", False):
            gates = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        else:
            gates = x @ self.weight.T""",
    ).replace(
        "        y = (y * scores[..., None]).sum(axis=-2)",
        """        y = (y * scores[..., None]).sum(axis=-2)
        if getattr(self.config, "fp32_router", False):
            y = y.astype(x.dtype)""",
    )
    language.write_text(src)
    path = root / "mlx_vlm/utils.py"
    source = subprocess.check_output(
        ["git", "show", "HEAD:mlx_vlm/utils.py"], cwd=root, text=True
    )
    a = source.index('    elif model_type == "deepseek_vl_v2" and (')
    b = source.index('    elif model_type == "qwen3_5"', a)
    source = (
        source[:a]
        + """    elif model_type == "deepseek_vl_v2" and "UnlimitedSVGForCausalLM" in architectures:
        model_type = "unlimited_svg"
    elif model_type == "deepseek_vl_v2" and "DeepseekOCRForCausalLM" in architectures:
        model_type = "deepseekocr"
"""
        + source[b:]
    )
    source = source.replace(
        "        images = [process_image(img, resize_shape, image_processor) for img in images]",
        """        # Some checkpoints require alpha compositing before generic RGB conversion.
        prepare_source = getattr(processor, "prepare_source_image", None)
        if prepare_source is not None:
            images = [prepare_source(img) for img in images]
        images = [process_image(img, resize_shape, image_processor) for img in images]""",
    )
    path.write_text(source)
    routing_tests = root / "mlx_vlm/tests/test_models.py"
    originals = subprocess.check_output(
        ["git", "show", "HEAD:mlx_vlm/tests/test_models.py"], cwd=root, text=True
    )
    case = '"architectures": ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"],'
    before, selected = originals.split(case, 1)
    routing_tests.write_text(
        before + case + selected.replace('"deepseekocr",', '"unlimited_svg",', 1)
    )
    test = root / "mlx_vlm/tests/test_unlimited_svg.py"
    test.write_text("""from PIL import Image
from mlx_vlm.models.unlimited_svg.processing import UnlimitedSVGProcessor
from mlx_vlm.utils import get_model_type


def test_unlimited_svg_checkpoint_routing():
    config = {"model_type": "deepseek_vl_v2", "architectures": ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"]}
    assert get_model_type(config) == "unlimited_svg"
    config["architectures"] = ["DeepseekOCRForCausalLM"]
    assert get_model_type(config) == "deepseekocr"


def test_transparent_pixel_is_white():
    img = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
    img.putpixel((1, 0), (1, 2, 3, 255))
    out = UnlimitedSVGProcessor.prepare_source_image(img)
    assert out.getpixel((0, 0)) == (255, 255, 255)
    assert out.getpixel((1, 0)) == (1, 2, 3)


def test_unlimited_svg_router_projects_in_float32():
    import mlx.core as mx
    from mlx_vlm.models.deepseekocr.config import TextConfig
    from mlx_vlm.models.deepseekocr.language import MoEGate

    config = TextConfig(hidden_size=16, n_routed_experts=8, num_experts_per_tok=3)
    config.fp32_router = True
    layer = MoEGate(config)
    mx.random.seed(52)
    layer.weight = mx.random.normal((8, 16)).astype(mx.bfloat16)
    x = mx.random.normal((1, 4, 16)).astype(mx.bfloat16)
    indices, scores = layer(x)
    all_scores = mx.softmax(x.astype(mx.float32) @ layer.weight.astype(mx.float32).T,
                            axis=-1, precise=True)
    assert scores.dtype == mx.float32
    assert mx.array_equal(scores, mx.take_along_axis(all_scores, indices, axis=-1)).item()
    config.fp32_router = False
    assert layer(x)[1].dtype == mx.bfloat16
""")
    diff(
        root,
        [
            "mlx_vlm/models/deepseekocr/language.py",
            "mlx_vlm/utils.py",
            "mlx_vlm/models/unlimited_svg",
            "mlx_vlm/tests/test_unlimited_svg.py",
            "mlx_vlm/tests/test_models.py",
        ],
        ROOT / "contributions/mlx-vlm-unlimited-svg.patch",
    )


if __name__ == "__main__":
    baidu()
    vlm()
