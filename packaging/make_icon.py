"""Draws the StemLab icon (8 level bars on a dark rounded square): packaging/icon.png (1024) and icon.ico. Run once; both
files are committed. The Mac .icns is made from the PNG during the build."""
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
S = 1024
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle((64, 64, S - 64, S - 64), radius=200, fill=(16, 20, 34, 255))
heights = [250, 410, 320, 560, 470, 620, 360, 270]
colors = [(255, 107, 107), (255, 159, 67), (254, 202, 87), (91, 227, 160), (72, 219, 251), (76, 195, 255), (162, 135, 255), (255, 121, 198)]
w, gap = 64, 28
x = (S - (8 * w + 7 * gap)) // 2
for h, c in zip(heights, colors):
    d.rounded_rectangle((x, (S - h) // 2, x + w, (S + h) // 2), radius=w // 2, fill=c + (255,))
    x += w + gap
img.save(HERE / "icon.png")
img.save(HERE / "icon.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
