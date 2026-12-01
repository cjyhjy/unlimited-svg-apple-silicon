"""Compare eight inputs with Baidu's pinned example and reviewed HF transform on CPU."""

import ast
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from unlimited_svg.common import pixels, prompt
from unlimited_svg.torch_backend import official_module


def main():
    model_dir = ROOT / "models/official"
    example = ROOT / "upstream/Unlimited-SVG/infer_hf.py"
    tree = ast.parse(example.read_text())
    flatten = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "flatten_alpha"
    )
    # Import only the pure PIL function. The example performs downloads and CUDA work at module scope.
    scope = {"Image": Image}
    exec(
        compile(ast.Module(body=[flatten], type_ignores=[]), str(example), "exec"),
        scope,
    )
    official = official_module(model_dir)
    transform = official.BasicImageTransform(
        mean=(0.5,) * 3, std=(0.5,) * 3, normalize=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    _, prefix = prompt(model_dir)
    reference = (
        [tokenizer.bos_token_id]
        + [tokenizer.convert_tokens_to_ids("<image>")] * 1057
        + tokenizer.encode(" SVG:", add_special_tokens=False)
    )
    if reference != prefix:
        raise ValueError("HF tokenizer differs on official prompt")
    results = {}
    for path in sorted((ROOT / "benchmarks/fixtures").glob("*.png")):
        with Image.open(path) as source:
            image = scope["flatten_alpha"](ImageOps.exif_transpose(source))
            prepared = ImageOps.pad(
                image,
                (2048, 2048),
                method=Image.Resampling.BICUBIC,
                color=(127, 127, 127),
            )
        actual = torch.from_numpy(pixels(path)).permute(2, 0, 1)
        expected = transform(prepared)
        results[path.name] = float((actual - expected).abs().max())
    if max(results.values()) != 0:
        raise ValueError(results)
    dest = ROOT / "benchmarks/research/preprocess_parity.json"
    dest.write_text(
        json.dumps(
            {"prompt_tokens_equal": len(reference), "max_abs_pixel_error": results},
            indent=2,
        )
        + "\n"
    )
    print(dest.read_text())


if __name__ == "__main__":
    main()
