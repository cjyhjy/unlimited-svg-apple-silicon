"""Materialize a strictly re-loadable native checkpoint in a fresh directory."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import mlx.core as mx
from mlx.utils import tree_flatten
from .native import load


def convert(source, dest, precision):
    source, dest = Path(source), Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    model, _ = load(source, precision)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        tmp = Path(tmp)
        cfg = json.loads((source / "config.json").read_text())
        cfg["unlimited_svg_format"] = {"version": 1, "precision": precision}
        (tmp / "config.json").write_text(json.dumps(cfg, indent=2))
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "processor_config.json",
            "LICENSE",
        ):
            shutil.copy(source / name, tmp / name)
        mx.save_safetensors(
            str(tmp / "model.safetensors"), dict(tree_flatten(model.parameters()))
        )
        del model
        mx.clear_cache()
        load(tmp, precision)
        tmp.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--precision",
        choices=("bf16", "fp16", "int8", "int4", "int4-experts"),
        default="bf16",
    )
    a = p.parse_args()
    convert(a.source, a.destination, a.precision)
