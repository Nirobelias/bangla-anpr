"""Turn character boxes on a plate crop into text."""
from dataclasses import dataclass, field

import numpy as np

from .charset import CLASSES, DIGITS, LETTERS, METRO, ascii_digits
from .detect import Detector


@dataclass
class Reading:
    text: str
    score: float
    valid: bool
    boxes: list = field(default_factory=list)

    @property
    def key(self):
        """Same plate, same key: digits as 0-9, no dashes or spaces."""
        return normalise(self.text)


def normalise(text):
    return "".join(ch for ch in ascii_digits(text) if ch not in " -\n\t")


def group_lines(boxes):
    """Split boxes into rows by vertical overlap, following a tilted plate, then sort left to right."""
    rows = []
    for b in sorted(boxes, key=lambda b: b.x1):
        cy, h = (b.y1 + b.y2) / 2, b.y2 - b.y1
        best = None
        for row in rows:
            last = row[-1]
            gap = abs((last.y1 + last.y2) / 2 - cy) / max(1.0, min(h, last.y2 - last.y1))
            if gap < .6 and (best is None or gap < best[0]):
                best = (gap, row)
        if best:
            best[1].append(b)
        else:
            rows.append([b])
    return sorted(rows, key=lambda r: np.mean([(b.y1 + b.y2) / 2 for b in r]))


def compose(boxes):
    """District [metro] - letter / two digits - four digits. Other layouts are kept as read."""
    tokens = [CLASSES[b.cls] for row in group_lines(boxes) for b in row]
    digits = [t for t in tokens if t in DIGITS]
    words = [t for t in tokens if t not in DIGITS]
    letters = [t for t in words if t in LETTERS]
    places = [t for t in words if t not in LETTERS and t != METRO]
    valid = len(digits) == 6 and len(letters) == 1 and len(places) == 1 and words.count(METRO) <= 1
    if valid:
        top = places[0] + (" " + METRO if METRO in words else "") + "-" + letters[0]
        return top + " " + "".join(digits[:2]) + "-" + "".join(digits[2:]), True
    return " ".join("".join(CLASSES[b.cls] for b in row) for row in group_lines(boxes)), False


class PlateReader:
    def __init__(self, path="models/reader.onnx", conf=.35):
        self.net = Detector(path, conf, iou=.35)

    def __call__(self, crop):
        boxes = self.net(crop)
        if not boxes:
            return Reading("", 0.0, False)
        text, valid = compose(boxes)
        return Reading(text, float(np.mean([b.score for b in boxes])), valid, boxes)
