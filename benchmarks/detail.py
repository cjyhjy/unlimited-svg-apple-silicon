"""Foreground geometry and colored line coverage on original-content coordinates."""

import numpy as np
from PIL import Image
from scripts.quality import FIXTURES, content_box


def aligned_case(folder):
    with Image.open(FIXTURES / (folder.name + ".png")) as original:
        ref = np.asarray(original.convert("RGB").resize((512, 512)), np.float32) / 255
        box = content_box(original)
    with Image.open(folder / "render.png") as image:
        out = (
            np.asarray(
                image.convert("RGB").resize((512, 512)).crop(box).resize((512, 512)),
                np.float32,
            )
            / 255
        )
    return ref, out


def details(folder):
    if folder.name not in ("chart", "geometry"):
        return {}
    a, b = aligned_case(folder)

    def mask(img, c):
        r, g, b = img.transpose(2, 0, 1)
        if c == "blue":
            return (b - r > 0.10) & (g - r > 0.045)
        if c == "red":
            return (r - b > 0.14) & (r - g > 0.13)
        return (g - r > 0.08) & (g - b > 0.065)

    if folder.name == "geometry":
        result = {}
        for color in ("blue", "red"):
            x, y = mask(a, color), mask(b, color)
            union = (x | y).sum()
            result[color + "_iou"] = float((x & y).sum() / union)
            if x.any() and y.any():

                def box(m):
                    i, j = np.where(m)
                    return np.array([j.min(), i.min(), j.max(), i.max()])

                result[color + "_bbox_max_error_px"] = int(
                    np.abs(box(x) - box(y)).max()
                )
        return result
    result = {}
    # Exclude legend, title, and axes. Count represented x-columns per series.
    for color in ("red", "green", "blue"):
        x, y = [mask(z[105:409, 50:489], color) for z in (a, b)]
        result[color + "_coverage_ratio"] = float(
            y.any(0).sum() / max(1, x.any(0).sum())
        )
    return result
