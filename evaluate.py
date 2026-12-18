"""Measure both models on generated images that training never saw, and save docs/results.json."""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from anpr.charset import CLASSES, DIGITS, LETTERS
from anpr.detect import Detector, drop_nested, iou_matrix
from anpr.pipeline import Recogniser
from anpr.reader import PlateReader, normalise
from anpr.synth import GlyphBank, plate_sample, scene_sample

SEED = 987654


def plates(n=600):
    det, bank, rng = Detector("models/plate.onnx", .2), GlyphBank(), np.random.default_rng(SEED)
    tp = fp = total = 0
    ious, ms = [], []
    for _ in range(n):
        img, gt, _ = scene_sample(bank, rng, (640, 512))
        t = time.perf_counter(); found = drop_nested(det(img)); ms.append((time.perf_counter() - t) * 1e3)
        total += len(gt)
        free = set(range(len(gt)))
        for b in sorted(found, key=lambda b: -b.score):
            m = iou_matrix(np.array([[b.x1, b.y1, b.x2, b.y2]]), gt[:, 1:])[0] if len(gt) else np.zeros(0)
            j = max(free, key=lambda k: m[k], default=None)
            if j is not None and m[j] >= .5:
                free.discard(j); tp += 1; ious.append(m[j])
            else:
                fp += 1
    return dict(images=n, plates=total, precision=tp / max(1, tp + fp), recall=tp / total,
                mean_iou=float(np.mean(ious)), median_ms=float(np.median(ms)))


def reading(style, held_out, n=400):
    read, bank, rng = PlateReader(), GlyphBank(), np.random.default_rng(SEED + 1)
    exact = chars = right = 0
    ms = []
    for _ in range(n):
        img, gt, text, _ = plate_sample(bank, rng, style=style, held_out=held_out)
        t = time.perf_counter(); r = read(img); ms.append((time.perf_counter() - t) * 1e3)
        exact += r.key == normalise(text)
        p = np.array([[b.x1, b.y1, b.x2, b.y2] for b in r.boxes]).reshape(-1, 4)
        m = iou_matrix(gt[:, 1:], p) if len(p) else np.zeros((len(gt), 0))
        for i, g in enumerate(gt):
            chars += 1
            if m.shape[1] and m[i].max() >= .4:
                right += r.boxes[int(m[i].argmax())].cls == int(g[0])
    return dict(plates=n, whole_plate=exact / n, token=right / chars, median_ms=float(np.median(ms)))


def end_to_end(n=300):
    """Scene in, correct plate text out, for plates at least 90 px wide in a 1280 px frame."""
    rec, bank, rng = Recogniser(), GlyphBank(), np.random.default_rng(SEED + 2)
    ok = total = 0
    for _ in range(n):
        img, gt, texts = scene_sample(bank, rng, (1280, 1024), vehicles=1)
        got = {r.key for _, r in rec(img)}
        for g, (text, _) in zip(gt, texts):
            if g[3] - g[1] >= 90:
                total += 1; ok += normalise(text) in got
    return dict(plates=total, read_correctly=ok / max(1, total))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    res = dict(note="Generated images only. Not measured on real photographs.", detector=plates(),
               reader={"printed, fonts seen in training": reading("print", False),
                       "printed, new font": reading("print", True),
                       "handwriting style, fonts seen in training": reading("hand", False),
                       "handwriting style, new font": reading("hand", True)},
               end_to_end=end_to_end())
    Path("docs").mkdir(exist_ok=True)
    Path("docs/results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
