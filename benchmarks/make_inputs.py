"""Create the six drawn inputs. The screenshot and public-domain photo ship as PNG."""

from pathlib import Path
import math
import random
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "fixtures"
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def canvas(w=512, h=512):
    im = Image.new("RGB", (w, h), "white")
    return im, ImageDraw.Draw(im)


def label(draw, xy, s, size=20, color="#192c3d"):
    draw.text(xy, s, font=ImageFont.truetype(FONT, size), fill=color)


def arrow(d, start, end):
    d.line((start, end), fill="#43677e", width=3)
    x, y = end
    d.polygon([(x, y), (x - 9, y - 5), (x - 9, y + 5)], fill="#43677e")


def generate():
    im, d = canvas()
    d.rectangle((54, 165, 210, 330), fill="#216e91")
    d.ellipse((266, 165, 430, 329), fill="#e86845")
    im.save(OUT / "geometry.png")
    im, d = canvas()
    d.rounded_rectangle((64, 64, 448, 448), 85, fill="#173c50")
    d.polygon(
        [(115, 335), (247, 134), (380, 335), (303, 335), (247, 242), (187, 335)],
        fill="#f3bb56",
    )
    im.save(OUT / "logo.png")
    im, d = canvas()
    label(d, (49, 146), "图像与向量", 49)
    label(d, (50, 244), "SVG  2026", 48, "#267c86")
    im.save(OUT / "text.png")
    im, d = canvas(720, 420)
    label(d, (38, 30), "Visual token encoder", 31)
    for i, (name, col) in enumerate(
        [("Image", "#e6f1f5"), ("Encoder", "#f8e9cc"), ("Tokens", "#e4f2e9")]
    ):
        x = 35 + i * 238
        d.rounded_rectangle(
            (x, 146, x + 164, 236), 12, fill=col, outline="#274758", width=3
        )
        label(d, (x + 22, 173), name, 25)
        if i < 2:
            arrow(d, (x + 167, 191), (x + 228, 191))
    d.line([(353, 237), (353, 307), (590, 307), (590, 239)], fill="#778995", width=3)
    label(d, (405, 316), "residual", 18)
    im.save(OUT / "architecture.png")
    im, d = canvas(640, 400)
    label(d, (28, 22), "Sample review", 28)
    for i, s in enumerate(("Read", "Check", "Export")):
        x = 30 + i * 207
        d.rounded_rectangle(
            (x, 145, x + 145, 216), 22, outline="#337865", width=3, fill="#e7f4ed"
        )
        label(d, (x + 26, 166), s, 22)
        if i < 2:
            arrow(d, (x + 147, 179), (x + 200, 179))
    im.save(OUT / "flow.png")
    im, d = canvas(720, 480)
    label(d, (32, 19), "Sensor readings", 28)
    for j in range(6):
        y = 100 + 55 * j
        d.line((65, y, 690, y), fill="#dce3ea", width=1)
        label(d, (17, y - 8), str(100 - 20 * j), 16)
    rng = random.Random(411)
    for j, col in enumerate(("#2d6c96", "#db694b", "#33885a")):
        pts = []
        for i in range(62):
            x = 68 + i * 10
            y = 242 + int(
                59 * math.sin(0.13 * i + j)
                + 36 * math.cos(0.33 * i - j)
                + rng.uniform(-15, 15)
            )
            pts.append((x, y))
            if i % 4 == 0:
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=col)
        d.line(pts, fill=col, width=3)
        label(d, (103 + j * 175, 407), "Series " + chr(65 + j), 20, col)
    im.save(OUT / "chart.png")


if __name__ == "__main__":
    generate()
