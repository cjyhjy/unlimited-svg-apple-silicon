"""Generate a deterministic high-detail length challenge from the public-domain photo."""

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

root = Path(__file__).parent
im = Image.open(root / "fixtures/natural.png").convert("RGB")
canvas = Image.new("RGB", (1152, 1152), "#faf8ef")
d = ImageDraw.Draw(canvas)
for row in range(4):
    for col in range(4):
        i = 4 * row + col
        crop = im.crop((9 * col, 8 * row, 512 - 10 * row, 512 - 8 * col))
        if i % 2:
            crop = ImageOps.mirror(crop)
        if i % 3 == 0:
            crop = ImageOps.colorize(ImageOps.grayscale(crop), "#162847", "#f3c19d")
        x, y = 12 + col * 285, 12 + row * 285
        canvas.paste(crop.resize((270, 266), Image.Resampling.LANCZOS), (x, y))
        d.line((x, y + 269, x + 270, y + 269), width=3, fill="#31576b")
(root / "long").mkdir(exist_ok=True)
canvas.save(root / "long/gallery.png")
ImageOps.mirror(im).save(root / "long/photo-mirror.png")
ImageOps.autocontrast(im, cutoff=2).save(root / "long/photo-contrast.png")
