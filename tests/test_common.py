from pathlib import Path
from xml.etree import ElementTree
import pytest
from PIL import Image
from unlimited_svg.common import extract, prepare, prompt
from unlimited_svg.run import render_score

ROOT = Path(__file__).resolve().parents[1]


def test_rgba_letterbox(tmp_path):
    p = tmp_path / "t.png"
    Image.new("RGBA", (8, 4), (240, 10, 0, 0)).save(p)
    im = prepare(p)
    assert im.size == (2048, 2048)
    assert im.getpixel((1024, 1024)) == (255, 255, 255)
    assert im.getpixel((0, 0)) == (127, 127, 127)


def test_extract_and_truncation():
    assert extract("answer <svg>") is None
    assert extract("before <svg><g/></svg> after") == "<svg><g/></svg>"
    with pytest.raises(ElementTree.ParseError):
        extract("<svg><g></svg>")


def test_render_white(tmp_path):
    p = tmp_path / "white.png"
    Image.new("RGB", (32, 32), "white").save(p)
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"><rect width="32" height="32" fill="white"/></svg>'
    assert render_score(svg, p, tmp_path / "render.png") == 1


def test_actual_prompt():
    root = ROOT / "models/official"
    if not (root / "tokenizer.json").exists():
        pytest.skip("pinned tokenizer required")
    _, ids = prompt(root)
    assert ids == [0] + [128815] * 1057 + [125430, 28]


def test_measured_termination(tmp_path):
    import numpy as np
    from tokenizers import Tokenizer, models
    from tokenizers.decoders import Fuse
    from unlimited_svg.run import generate

    words = {"<svg>": 0, "<eos>": 1, "</svg>": 2}
    tok = Tokenizer(models.WordLevel(words))
    tok.decoder = Fuse()

    class Backend:
        device = "cpu"

        def __init__(self, tokens):
            self.tokens = iter(tokens)

        def encode(self, data):
            return None

        def sync_features(self, data):
            pass

        def prefill(self, ids, features):
            return next(self.tokens)

        def choose(self, value):
            return np.array(value)

        def step(self, token):
            return next(self.tokens)

    image = tmp_path / "input.png"
    Image.new("RGB", (4, 4), "white").save(image)
    for reason, tokens, limit in [
        ("eos", [0, 1], 2),
        ("limit", [0], 1),
        ("svg_close", [0, 2], 2),
    ]:
        row = generate(Backend(tokens), tok, [0], image, limit, tmp_path / reason)
        assert row["stop"] == reason
        assert row["complete"] == (reason == "svg_close")
