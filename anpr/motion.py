"""Background subtraction, following section 4.1 of the paper.

One frame in `keep_every` is kept. The background is the median of at least
`min_frames` kept frames and is rebuilt every `refresh_s` seconds. Moving regions
smaller than `min_area` pixels are dropped.
"""
from collections import deque

import cv2
import numpy as np


class MotionFinder:
    def __init__(self, keep_every=20, min_frames=50, refresh_s=600, min_area=4500, diff=28, pad=.12):
        self.keep_every, self.min_frames, self.refresh_s = keep_every, min_frames, refresh_s
        self.min_area, self.diff, self.pad = min_area, diff, pad
        self.kept, self.background, self.built_at, self.n = deque(maxlen=max(min_frames, 1)), None, None, 0

    def __call__(self, frame, t):
        """Boxes (x1, y1, x2, y2) of moving objects. None means still learning the background."""
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.n % self.keep_every == 0:
            self.kept.append(gray)
        self.n += 1
        due = self.built_at is None or t - self.built_at >= self.refresh_s
        if due and len(self.kept) >= self.min_frames:
            self.background, self.built_at = np.median(np.stack(self.kept), 0).astype(np.uint8), t
        if self.background is None:
            return None
        mask = (cv2.absdiff(gray, self.background) > self.diff).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        H, W = gray.shape
        found = []
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            px, py = int(w * self.pad), int(h * self.pad)
            found.append((max(0, x - px), max(0, y - py), min(W, x + w + px), min(H, y + h + py)))
        return found
