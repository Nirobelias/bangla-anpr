"""Draws docs/examples.jpg: generated street scenes with the plates found and read."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from anpr.pipeline import Recogniser  # noqa: E402
from anpr.synth import FONTS, GlyphBank, scene_sample  # noqa: E402

rng, bank, rec, tiles = np.random.default_rng(31), GlyphBank(), Recogniser(), []
font = ImageFont.truetype(str(FONTS / "noto-sans-bengali-700.ttf"), 30, layout_engine=ImageFont.Layout.RAQM)
while len(tiles) < 4:
    img, gt, _ = scene_sample(bank, rng, (1280, 1024), vehicles=1)
    if not len(gt) or gt[0][3] - gt[0][1] < 170 or img.mean() < 70:
        continue
    found = rec(img)
    for b, _ in found:
        cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (26, 198, 255), 6)
    small = cv2.resize(img[100:1000], (560, 394), interpolation=cv2.INTER_AREA)
    page = Image.new("RGB", (560, 450), "white")
    page.paste(Image.fromarray(small[..., ::-1]))
    text = found[0][1].text.replace("-", "  ") if found else ""
    ImageDraw.Draw(page).text((8, 398), text, (20, 24, 27), font=font, language="bn")
    tiles.append(np.asarray(page)[..., ::-1])
gap = np.full((450, 12, 3), 255, np.uint8)
rows = [np.hstack([tiles[i], gap, tiles[i + 1]]) for i in (0, 2)]
cv2.imwrite(str(Path(__file__).with_name("examples.jpg")), np.vstack(rows), [1, 88])
