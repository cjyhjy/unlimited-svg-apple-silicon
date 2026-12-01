"""Evaluate the original content area and the complete padded model canvas separately."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image, ImageOps
from unlimited_svg.common import prepare

FIXTURES = Path("benchmarks/fixtures")


def content_box(image):
    w, h = image.size
    ratio = 512 / max(w, h)
    w, h = round(w * ratio), round(h * ratio)
    left, top = (512 - w) // 2, (512 - h) // 2
    return left, top, left + w, top + h


def quality(path):
    fixture = FIXTURES / (path.name + ".png")
    with Image.open(fixture) as orig:
        box = content_box(ImageOps.exif_transpose(orig))
    ref = prepare(fixture).resize((512, 512), Image.Resampling.LANCZOS).crop(box)
    with Image.open(path / "render.png") as rendered:
        out = (
            rendered.convert("RGB")
            .resize((512, 512), Image.Resampling.LANCZOS)
            .crop(box)
        )
    a = np.asarray(ref.resize((256, 256), Image.Resampling.LANCZOS), np.float64) / 255
    b = np.asarray(out.resize((256, 256), Image.Resampling.LANCZOS), np.float64) / 255

    def blocks(arr):
        lum = arr @ np.array([0.2126, 0.7152, 0.0722])
        return lum.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(1024, 64)

    x, y = blocks(a), blocks(b)
    ux, uy = x.mean(1), y.mean(1)
    vx, vy = x.var(1), y.var(1)
    cov = ((x - ux[:, None]) * (y - uy[:, None])).mean(1)
    ssim = (
        (2 * ux * uy + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((ux**2 + uy**2 + 0.01**2) * (vx + vy + 0.03**2))
    ).mean()
    root = ET.parse(path / "output.svg").getroot()
    text = " ".join(
        "".join(n.itertext()) for n in root.iter() if n.tag.split("}")[-1] == "text"
    )
    return dict(
        content_rgb_similarity=float(1 - np.abs(a - b).mean()),
        block_ssim=float(ssim),
        paths=sum(n.tag.split("}")[-1] == "path" for n in root.iter()),
        svg_text=text,
        chinese_literal=("图像与向量" in text) if path.name == "text" else None,
        latin_literal=("SVG" in text and "2026" in text)
        if path.name == "text"
        else None,
    )


if __name__ == "__main__":
    import sys

    for folder in sys.argv[1:]:
        for p in Path(folder).glob("*/metrics.json"):
            row = json.loads(p.read_text())
            if row["rendered"]:
                (p.parent / "quality.json").write_text(
                    json.dumps(quality(p.parent), indent=2, ensure_ascii=False) + "\n"
                )
