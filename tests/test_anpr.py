import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from anpr.charset import CLASSES, INDEX, ascii_digits  # noqa: E402
from anpr.detect import Box  # noqa: E402
from anpr.gate import AccessList, ExcelLog  # noqa: E402
from anpr.motion import MotionFinder  # noqa: E402
from anpr.pipeline import Recogniser, Watcher  # noqa: E402
from anpr.reader import PlateReader, Reading, compose, normalise  # noqa: E402
from anpr.synth import GlyphBank, draw_plate, plain_text, plate_sample, scene_sample  # noqa: E402

LINES = [["ঢাকা", "মেট্রো", None, "গ"], ["১", "২", None, "৩", "৪", "৫", "৬"]]


def boxes_for(lines, tilt=0.0):
    out = []
    for r, row in enumerate(lines):
        x = 5
        for t in row:
            w = 60 if t and len(t) > 1 else 18
            if t:
                out.append(Box(x, 10 + r * 50 + tilt * x, x + w, 40 + r * 50 + tilt * x, .9, INDEX[t]))
            x += w + 6
    return out


def test_105_classes():
    assert len(CLASSES) == 105


@pytest.mark.parametrize("tilt", [0, .12, -.12])
def test_reading_order(tilt):
    b = boxes_for(LINES, tilt)
    np.random.default_rng(0).shuffle(b)
    assert compose(b) == ("ঢাকা মেট্রো-গ ১২-৩৪৫৬", True)


def test_incomplete_plate_is_not_valid():
    text, ok = compose(boxes_for(LINES)[:-1])
    assert not ok and "৩৪৫" in text


def test_digits_and_keys():
    assert ascii_digits("১২-৩৪৫৬") == "12-3456"
    assert normalise("ঢাকা মেট্রো-গ ১২-৩৪৫৬") == normalise("ঢাকা মেট্রো গ 12 3456")


def test_gate(tmp_path):
    f = tmp_path / "allowed.csv"
    with open(f, "w", newline="", encoding="utf-8") as h:
        csv.writer(h).writerows([["plate", "owner"], ["ঢাকা মেট্রো-গ 12-3456", "A"]])
    a = AccessList(f)
    assert a.decide(Reading("ঢাকা মেট্রো-গ ১২-৩৪৫৬", .9, True)) == "OPEN"
    assert a.decide(Reading("ঢাকা মেট্রো-গ ১২-৩৪৫৭", .9, True)) == "FLAG"
    assert a.decide(Reading("ঢাকা মেট্রো-গ ১২-৩৪৫৬", .9, False)) == "CHECK"


def test_excel_log_appends(tmp_path):
    p = tmp_path / "log.xlsx"
    for _ in range(2):
        ExcelLog(p).add(Reading("ফেনী-ক ১১-২২৩৩", .8, True), "FLAG")
    rows = list(load_workbook(p).active.values)
    assert len(rows) == 3 and rows[2][3] == "ফেনী-ক 11-2233"


def test_motion_finds_only_what_moves():
    rng = np.random.default_rng(0)
    still = rng.integers(60, 120, (240, 320, 3), np.uint8)
    m = MotionFinder(keep_every=1, min_frames=10, min_area=1500)
    assert m(still, 0) is None
    for i in range(12):
        m(still, i)
    assert m(still, 20) == []
    moved = still.copy()
    moved[80:160, 100:200] = 250
    moved[10:20, 10:20] = 250                             # too small
    (x1, y1, x2, y2), = m(moved, 21)
    assert x1 < 100 and y1 < 80 and x2 > 199 and y2 > 159


class Fake:
    def __init__(self, texts):
        self.texts = iter(texts)

    def __call__(self, img):
        t = next(self.texts)
        return [(Box(0, 0, 5, 5, .9), Reading(t, .9, bool(t)))] if t is not None else []


def test_watcher_needs_votes_and_reports_once():
    w = Watcher(Fake(["ক১", "ক২", "ক১", "ক১", "ক১", "ক১"]), motion=lambda f, t: [(0, 0, 9, 9)], votes=3)
    out = [[r.text for r in w.step(np.zeros((9, 9, 3), np.uint8), i * .1)[0]] for i in range(6)]
    assert out == [[], [], [], ["ক১"], [], []]


def test_reader_on_clean_plates():
    read, bank, rng, ok = PlateReader(), GlyphBank(), np.random.default_rng(1), 0
    for _ in range(20):
        img, _, text, _ = plate_sample(bank, rng, style="print")
        ok += read(img).key == normalise(text)
    assert ok >= 15


def test_video_end_to_end(tmp_path):
    """A car drives into an empty street; its plate is read and logged."""
    rng, bank = np.random.default_rng(8), GlyphBank()
    plate, _, _ = draw_plate(LINES, bank, rng, style="print")
    w = Watcher(Recogniser(), MotionFinder(keep_every=1, min_frames=15), votes=3)
    street = np.full((720, 960, 3), 110, np.uint8); street[:300] = (200, 180, 160)
    got = []
    for i in range(45):
        f = street.copy()
        if i >= 18:
            x = 60 + (i - 18) * 12
            cv2.rectangle(f, (x, 250), (x + 420, 600), (40, 40, 150), -1)
            cv2.rectangle(f, (x + 60, 180), (x + 360, 330), (50, 40, 35), -1)
            p = cv2.resize(plate, (200, int(200 * plate.shape[0] / plate.shape[1])), interpolation=cv2.INTER_AREA)
            f[440:440 + p.shape[0], x + 110:x + 310] = p
        f = np.clip(f + rng.normal(0, 3, f.shape), 0, 255).astype(np.uint8)
        got += [r.text for r in w.step(f, i / 10)[0]]
    assert got == [plain_text(LINES).replace("\n", " ")]


def test_drop_nested_keeps_one_box_per_plate():
    from anpr.detect import Box, drop_nested
    outer, inner, other = Box(10, 10, 110, 60, .9), Box(50, 30, 105, 58, .5), Box(200, 10, 300, 60, .4)
    assert drop_nested([inner, outer, other]) == [outer, other]
