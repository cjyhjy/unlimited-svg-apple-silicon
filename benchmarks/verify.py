"""Verify the release examples, correctness counts, and 30K evidence without weights."""

import hashlib
import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import resvg_py
from PIL import Image

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    data = json.loads((ROOT / "results.json").read_text())
    fixtures = {p.stem: p for p in (ROOT / "fixtures").glob("*.png")}
    if len(fixtures) != 8:
        raise ValueError("Expected eight canonical inputs")
    count = 0
    for name in ("mlx-bf16", "mps-bf16", "native-int8"):
        for sample, fixture in fixtures.items():
            record = data[name][sample]
            svg = ROOT / "outputs" / name / (sample + ".svg")
            if (
                not record["rendered"]
                or digest(fixture) != record["input_sha256"]
                or digest(svg) != record["svg_sha256"]
            ):
                raise ValueError(f"Digest or record mismatch: {name}/{sample}")
            ET.parse(svg)
            with Image.open(
                io.BytesIO(
                    resvg_py.svg_to_bytes(
                        svg_string=svg.read_text(), width=512, height=512
                    )
                )
            ) as image:
                image.load()
                if max(image.size) != 512:
                    raise ValueError(f"Unexpected raster dimensions: {svg}")
            count += 1
    for standard, optimized in (
        ("native-int8", "profile-int8"),
        ("mlx-bf16", "profile-bf16"),
    ):
        for sample in fixtures:
            if (
                data[standard][sample]["token_ids_sha256"]
                != data[optimized][sample]["token_ids_sha256"]
            ):
                raise ValueError(f"{optimized} token mismatch: {sample}")
    for name in ("long-capacity", "mps-long-capacity"):
        record = data[name]["natural"]
        if (
            record["tokens"] != 30000
            or not record["stress"]
            or "30000" not in record["milestones_s"]
        ):
            raise ValueError(f"Missing measured 30K record: {name}")
    logo = data["reference-mlx-int8"]["logo"]
    if (
        digest(ROOT / "reference/logo.png") != logo["input_sha256"]
        or digest(ROOT / "outputs/upstream-logo/mlx-int8-raw.txt")
        != logo["raw_text_sha256"]
        or logo["complete"]
    ):
        raise ValueError("Upstream logo truncation evidence differs")
    print(
        f"{len(fixtures)} canonical inputs, {count} SVG digests and rerenders, 16 token comparisons, 2 Metal 30K records and the upstream logo failure verified"
    )


if __name__ == "__main__":
    verify()
