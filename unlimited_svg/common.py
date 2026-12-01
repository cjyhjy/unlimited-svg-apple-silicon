import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer

VISION_TOKENS = 32 * 33 + 1
CONTEXT = 32768
SHARD = "model-00001-of-000001.safetensors"


def prepare(path):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("RGBA")
        rgb = Image.new("RGB", im.size, "white")
        rgb.paste(im, mask=im.getchannel("A"))
    return ImageOps.pad(
        rgb, (2048, 2048), Image.Resampling.BICUBIC, color=(127, 127, 127)
    )


def pixels(path):
    return (np.asarray(prepare(path), np.float32) / 255.0 - 0.5) / 0.5


def prompt(root):
    tok = Tokenizer.from_file(str(Path(root) / "tokenizer.json"))
    suffix = tok.encode(" SVG:", add_special_tokens=False).ids
    if (
        suffix != [125430, 28]
        or tok.token_to_id("<image>") != 128815
        or tok.token_to_id("<｜end▁of▁sentence｜>") != 1
    ):
        raise ValueError("Tokenizer differs from the reviewed Unlimited-SVG checkpoint")
    return tok, [0] + [128815] * VISION_TOKENS + suffix


def extract(raw):
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if not match:
        return None
    svg = match.group()
    if ET.fromstring(svg).tag.split("}")[-1] != "svg":
        raise ValueError("Invalid SVG root")
    return svg
