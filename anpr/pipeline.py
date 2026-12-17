"""Camera frames in, gate decisions out."""
from collections import Counter

from .detect import Detector, drop_nested
from .motion import MotionFinder
from .reader import PlateReader


def crop(img, b, pad=.06):
    h, w = img.shape[:2]
    px, py = (b.x2 - b.x1) * pad, (b.y2 - b.y1) * pad
    return img[max(0, int(b.y1 - py)):min(h, int(b.y2 + py) + 1), max(0, int(b.x1 - px)):min(w, int(b.x2 + px) + 1)]


class Recogniser:
    """Plates in a single image."""

    def __init__(self, plate_model="models/plate.onnx", reader_model="models/reader.onnx", conf=.2):
        self.plates, self.read = Detector(plate_model, conf), PlateReader(reader_model)

    def __call__(self, img):
        return [(b, self.read(crop(img, b))) for b in drop_nested(self.plates(img))]


class Watcher:
    """Video: find movement, look for plates there, and report a plate once enough frames agree."""

    def __init__(self, recogniser=None, motion=None, votes=3, forget_s=2.0, repeat_s=30.0):
        self.recognise, self.motion = recogniser or Recogniser(), motion or MotionFinder()
        self.votes, self.forget_s, self.repeat_s = votes, forget_s, repeat_s
        self.seen, self.best, self.last, self.reported = Counter(), {}, None, {}

    def step(self, frame, t):
        """Returns (readings confirmed now, everything found in this frame)."""
        if self.last is not None and t - self.last > self.forget_s:
            self.seen.clear(); self.best.clear(); self.last = None
        regions = self.motion(frame, t)
        found, confirmed = [], []
        for x1, y1, x2, y2 in regions or []:
            for b, r in self.recognise(frame[y1:y2, x1:x2]):
                b.x1 += x1; b.x2 += x1; b.y1 += y1; b.y2 += y1
                found.append((b, r))
        for _, r in found:
            self.last = t
            if not r.valid:
                continue
            self.seen[r.key] += 1
            if r.key not in self.best or r.score > self.best[r.key].score:
                self.best[r.key] = r
            if self.seen[r.key] >= self.votes and t - self.reported.get(r.key, -1e9) > self.repeat_s:
                self.reported[r.key] = t
                confirmed.append(self.best[r.key])
        return confirmed, found
