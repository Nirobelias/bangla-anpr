"""Generated training images: Bangla plates, and street scenes that contain them.

No real photographs are used. Plates are drawn with open Bangla fonts. For the
handwritten style every glyph is bent, tilted and thickened on its own, which
looks like sign-painter lettering but is not a substitute for real handwriting.
Pass a folder of real character images to GlyphBank to mix them in.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .charset import CLASSES, DIGITS, DISTRICTS, INDEX, LETTERS, METRO, METRO_CITIES

FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
TRAIN_PRINT = ["noto-sans-bengali-400", "noto-sans-bengali-700", "noto-serif-bengali-700", "hind-siliguri-600",
               "baloo-da-2-600", "anek-bangla-700"]
TRAIN_HAND = ["galada-400", "tiro-bangla-400", "baloo-da-2-600", "hind-siliguri-600"]
# Never used for training. They measure whether reading carries over to a new typeface.
TEST_PRINT, TEST_HAND = ["mina-700"], ["atma-500"]
GLYPH = 64


class GlyphBank:
    """Token image cache. `real_dir/<class text>/*.png` adds real dark-on-light handwriting samples."""

    def __init__(self, real_dir=None):
        self.cache, self.fonts, self.real = {}, {}, {}
        if real_dir:
            for c in CLASSES:
                files = sorted((Path(real_dir) / c).glob("*.[pj][np]g"))
                if files:
                    self.real[c] = files

    def get(self, token, font):
        key = (token, font)
        if key not in self.cache:
            f = self.fonts.setdefault(font, ImageFont.truetype(str(FONTS / f"{font}.ttf"), GLYPH,
                                                               layout_engine=ImageFont.Layout.RAQM))
            x0, y0, x1, y1 = f.getbbox(token, language="bn")
            im = Image.new("L", (x1 - x0 + 8, y1 - y0 + 8))
            ImageDraw.Draw(im).text((4 - x0, 4 - y0), token, 255, font=f, language="bn")
            self.cache[key] = np.asarray(im)
        return self.cache[key]

    def real_glyph(self, token, rng):
        im = 255 - cv2.imread(str(self.real[token][rng.integers(len(self.real[token]))]), 0)
        ys, xs = np.nonzero(im > 80)
        return im[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else im


def bend(g, rng):
    """Per-glyph handwriting distortion: tilt, slant, smooth warp, stroke weight."""
    p = 14
    g = cv2.copyMakeBorder(g, p, p, p, p, cv2.BORDER_CONSTANT)
    h, w = g.shape
    t = np.deg2rad(rng.uniform(-8, 8))
    sh, sx, sy = rng.uniform(-.22, .22), rng.uniform(.85, 1.15), rng.uniform(.85, 1.15)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    u, v = xx - w / 2, yy - h / 2
    mx = (np.cos(t) * u + np.sin(t) * v) / sx + sh * v + w / 2
    my = (-np.sin(t) * u + np.cos(t) * v) / sy + h / 2
    for m in (mx, my):
        n = cv2.resize(rng.normal(0, 1, (3, max(3, w // 30))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        m += n * rng.uniform(1, 3.2)
    g = cv2.remap(g, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
    k = rng.integers(0, 4)
    if k >= 2:
        g = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k), int(k))))
    ys, xs = np.nonzero(g > 60)
    return g[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else g


def random_text(rng):
    """Two lines of class tokens, as on a BRTA plate. None is a drawn dash that is not a class."""
    pick = lambda seq: seq[rng.integers(len(seq))]
    top = [pick(METRO_CITIES), METRO] if rng.random() < .45 else [pick(DISTRICTS)]
    d = [pick(DIGITS) for _ in range(6)]
    return [top + [None, pick(LETTERS)], d[:2] + [None] + d[2:]]


def plain_text(lines):
    out = []
    for ln in lines:
        s = ""
        for t in ln:
            s += "-" if t is None else (" " if t == METRO else "") + t
        out.append(s)
    return "\n".join(out)


def draw_plate(lines, bank, rng, style=None, held_out=False):
    """Returns a BGR plate, boxes (n, 5) and the style name."""
    style = style or ("hand" if rng.random() < .45 else "print")
    hand = style == "hand"
    H = 160
    one_line = hand and rng.random() < .15
    W = int(rng.uniform(1.75, 2.6) * H) if not one_line else int(rng.uniform(4, 5.5) * H)
    if hand:
        bg = rng.choice([[235, 235, 235], [60, 200, 240], [40, 40, 45], [150, 60, 30], [40, 110, 30], [40, 40, 170]])
    else:
        bg = np.array([238, 238, 238]) if rng.random() < .6 else np.array([70, 110, 20])
    bg = np.clip(bg + rng.normal(0, 10, 3), 0, 255)
    ink = np.array([25, 25, 25.]) if bg.mean() > 125 else np.array([240, 240, 240.])
    if hand and rng.random() < .3 and bg.mean() > 125:
        ink = np.array([[150, 30, 20], [30, 30, 170]][rng.integers(2)], float)
    img = np.ones((H, W, 3), np.float32) * bg
    if rng.random() < .7:
        cv2.rectangle(img, (4, 4), (W - 5, H - 5), ink.tolist(), int(rng.integers(2, 5)))
    fonts = (TEST_HAND if held_out else TRAIN_HAND) if hand else (TEST_PRINT if held_out else TRAIN_PRINT)
    font = fonts[rng.integers(len(fonts))]
    rows = [sum(lines, [])] if one_line else lines
    boxes, rowh = [], (H - 24) / len(rows)
    for r, row in enumerate(rows):
        gs = []
        for t in row:
            if t is None:
                g = np.zeros((10, 26), np.uint8); g[2:8, 2:24] = 255
            elif hand and t in bank.real and rng.random() < .6:
                g = bend(cv2.resize(bank.real_glyph(t, rng), None, fx=1.4, fy=1.4), rng)
            else:
                g = bank.get(t, font)
                g = bend(g, rng) if hand else g[4:-4, 4:-4]
            gs.append(g)
        gap = rng.uniform(6, 14)
        tw = sum(g.shape[1] for g in gs) + gap * (len(gs) - 1)
        s = min((W - 28) / tw, rowh * rng.uniform(.72, .92) / max(g.shape[0] for g in gs))
        x = (W - tw * s) / 2 + rng.uniform(-4, 4)
        mid = 12 + rowh * (r + .5)
        for t, g in zip(row, gs):
            w, h = max(2, int(g.shape[1] * s)), max(2, int(g.shape[0] * s))
            y = int(mid - h / 2 + (rng.uniform(-.05, .05) * rowh if hand else 0))
            X, Y = int(np.clip(x, 0, W - w)), int(np.clip(y, 0, H - h))
            a = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
            img[Y:Y + h, X:X + w] = img[Y:Y + h, X:X + w] * (1 - a) + ink * a
            if t is not None:
                boxes.append([INDEX[t], X, Y, X + w, Y + h])
            x += w + gap * s
    return img.clip(0, 255).astype(np.uint8), np.array(boxes, np.float32), style


def warp(img, boxes, M, size, fill):
    out = cv2.warpPerspective(img, M, size, flags=cv2.INTER_AREA, borderValue=fill)
    if len(boxes):
        c = boxes[:, [1, 2, 3, 2, 3, 4, 1, 4]].reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(c, M).reshape(-1, 4, 2)
        boxes = np.concatenate([boxes[:, :1], q.min(1), q.max(1)], 1).astype(np.float32)
    return out, boxes


def degrade(img, rng, strength=1.0):
    """Blur, low resolution, light, noise, dirt and JPEG artefacts."""
    h, w = img.shape[:2]
    if rng.random() < .5 * strength:
        f = rng.uniform(.4, .9)
        img = cv2.resize(cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA), (w, h))
    if rng.random() < .3 * strength:
        k = np.zeros((5, 5), np.float32); k[2] = .2
        img = cv2.filter2D(img, -1, cv2.warpAffine(k, cv2.getRotationMatrix2D((2, 2), float(rng.uniform(0, 180)), 1), (5, 5)))
    x = img.astype(np.float32)
    if rng.random() < .25 * strength:
        x *= rng.uniform(.25, .6)
    x = x * rng.uniform(.75, 1.2) + rng.uniform(-18, 18)
    g = np.linspace(rng.uniform(.75, 1.1), rng.uniform(.75, 1.1), w, dtype=np.float32)
    x = x * g[None, :, None] + cv2.randn(np.zeros((h, w, 3), np.float32), 0, float(rng.uniform(1, 9)))
    x = x.clip(0, 255).astype(np.uint8)
    if rng.random() < .4:
        x = cv2.imdecode(cv2.imencode(".jpg", x, [1, int(rng.integers(35, 90))])[1], 1)
    return x


def plate_sample(bank, rng, size=(224, 128), **kw):
    """A cropped plate as the reader sees it, with crop error and tilt."""
    lines = random_text(rng)
    img, boxes, style = draw_plate(lines, bank, rng, **kw)
    h, w = img.shape[:2]
    W, H = size
    s = min(W / w, H / h) * rng.uniform(.86, 1.02)
    cx, cy = W / 2 + rng.uniform(-5, 5), H / 2 + rng.uniform(-4, 4)
    dst = np.float32([[-w, -h], [w, -h], [w, h], [-w, h]]) * s / 2
    t = np.deg2rad(rng.uniform(-6, 6))
    dst = dst @ np.float32([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + [cx, cy]
    dst += rng.uniform(-5, 5, (4, 2))
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst.astype(np.float32))
    img, boxes = warp(img, boxes, M, size, tuple(rng.integers(20, 200, 3).tolist()))
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, W); boxes[:, [2, 4]] = boxes[:, [2, 4]].clip(0, H)
    return degrade(img, rng), boxes, plain_text(lines), style


def _c(rng, lo=20, hi=235):
    return tuple(int(v) for v in rng.integers(lo, hi, 3))


def background(W, H, rng):
    sky, road = np.array(_c(rng, 90, 240), float), np.array([rng.uniform(60, 150)] * 3)
    hz = int(H * rng.uniform(.25, .55))
    img = np.zeros((H, W, 3), np.uint8)
    img[:hz] = sky; img[hz:] = road
    for _ in range(rng.integers(4, 12)):
        x, w = int(rng.integers(-40, W)), int(rng.integers(20, 130))
        top = int(hz * rng.uniform(0, .9))
        cv2.rectangle(img, (x, top), (x + w, hz + int(rng.integers(0, 14))), _c(rng), -1)
        for _ in range(rng.integers(0, 6)):
            a, b = int(rng.integers(x, x + w)), int(rng.integers(top, hz + 1))
            cv2.rectangle(img, (a, b), (a + 8, b + 10), _c(rng), -1)
    for _ in range(rng.integers(0, 4)):
        cv2.line(img, (int(rng.integers(0, W)), hz), (int(rng.integers(-W, 2 * W)), H), _c(rng, 150, 250), int(rng.integers(1, 5)))
    return img


def draw_vehicle(img, rng, x, y, w, kind):
    """A rough rear or front view. Returns the plate centre and the widest plate that fits."""
    col, dark = _c(rng), (25, 25, 28)
    r = lambda a, b, c, d, f: cv2.rectangle(img, (int(x + a * w), int(y + b * w)), (int(x + c * w), int(y + d * w)), f, -1)
    if kind in ("car", "truck"):
        top = .0 if kind == "car" else -.5
        r(.06, .62, .22, .84, dark); r(.78, .62, .94, .84, dark)
        pts = np.array([[.16, top], [.84, top], [.95, .32], [1, .4], [1, .7], [0, .7], [0, .4], [.05, .32]]) * w + [x, y]
        cv2.fillPoly(img, [pts.astype(np.int32)], col)
        r(.2, top + .05, .8, .28, _c(rng, 20, 110))
        for a in (.03, .83):
            r(a, .4, a + .14, .5, (40, 40, 200) if rng.random() < .6 else (220, 240, 250))
        r(0, .66, 1, .72, _c(rng, 20, 120))
        return (x + .5 * w, y + rng.uniform(.5, .58) * w), .36 * w
    if kind == "cng":
        pts = np.array([[.2, -.35], [.8, -.35], [.95, .3], [.9, .7], [.1, .7], [.05, .3]]) * w + [x, y]
        cv2.fillPoly(img, [pts.astype(np.int32)], (50, 130, 40) if rng.random() < .7 else col)
        r(.24, -.28, .76, .12, _c(rng, 20, 110)); r(.04, .6, .16, .84, dark); r(.84, .6, .96, .84, dark)
        return (x + .5 * w, y + rng.uniform(.34, .5) * w), .6 * w
    r(.42, .4, .58, 1.05, dark); r(.28, -.1, .72, .25, col); r(.36, .12, .64, .22, (40, 40, 200))
    cv2.ellipse(img, (int(x + .5 * w), int(y - .35 * w)), (int(.22 * w), int(.34 * w)), 0, 0, 360, _c(rng), -1)
    return (x + .5 * w, y + .42 * w), .62 * w


def paste_plate(img, plate, centre, pw, rng):
    h, w = plate.shape[:2]
    ph = pw * h / w
    t = np.deg2rad(rng.uniform(-9, 9))
    q = np.float32([[-pw, -ph], [pw, -ph], [pw, ph], [-pw, ph]]) / 2
    q = q @ np.float32([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    q[:, 1] += q[:, 0] * rng.uniform(-.1, .1)
    q = (q * [rng.uniform(.8, 1), 1] + centre).astype(np.float32)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q)
    H, W = img.shape[:2]
    m = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H), flags=cv2.INTER_AREA)[..., None]
    img[:] = img * (1 - m) + cv2.warpPerspective(plate.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA) * m
    return [0, *q.min(0), *q.max(0)]


def scene_sample(bank, rng, size=(320, 256), vehicles=None, **kw):
    """A street scene with 0 to 3 vehicles, their plates and plate-like distractors. Boxes are the plates."""
    W, H = size
    k = W / 320
    img = background(W, H, rng)
    boxes, texts = [], []
    for _ in range(rng.integers(0, 4)):  # shop signs: lettering that is not a plate
        x, y, w = int(rng.integers(0, W - 40)), int(rng.integers(0, H // 3)), int(rng.integers(30, 120) * k)
        cv2.rectangle(img, (x, y), (x + w, y + w // 5 + 6), _c(rng), -1)
        cv2.putText(img, "".join(chr(rng.integers(65, 90)) for _ in range(7)), (x + 4, y + w // 5), 0, w / 190, _c(rng), 1)
    n = vehicles if vehicles is not None else rng.choice([0, 1, 1, 1, 2, 2, 3])
    for i in range(n):
        w = rng.uniform(.3, .85 if n == 1 else .42) * W
        x = rng.uniform(0, max(1, W / n - w)) + i * W / n
        y = rng.uniform(.28, .85) * H - .35 * w
        kind = ["car", "car", "truck", "cng", "bike"][rng.integers(5)]
        if kind == "bike":
            w *= .55
        centre, room = draw_vehicle(img, rng, x, y, w, kind)
        pw = room * rng.uniform(.75, 1.05)
        if not (pw / 2 < centre[0] < W - pw / 2 and pw / 4 < centre[1] < H - pw / 4) or pw < 22:
            continue
        lines = random_text(rng)
        plate, _, style = draw_plate(lines, bank, rng, **kw)
        boxes.append(paste_plate(img, plate, centre, pw, rng)); texts.append((plain_text(lines), style))
    return degrade(img.clip(0, 255).astype(np.uint8), rng, .7), np.array(boxes, np.float32).reshape(-1, 5), texts
