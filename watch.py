"""Read plates from an image, a video file or a camera.

    python watch.py photo.jpg
    python watch.py gate.mp4 --allowed allowed.csv --log plates.xlsx
    python watch.py rtsp://camera/stream --allowed allowed.csv
    python watch.py 0                        # first webcam
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from anpr.gate import AccessList, ExcelLog, GoogleSheetLog
from anpr.motion import MotionFinder
from anpr.pipeline import Recogniser, Watcher


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--allowed", help="CSV with a 'plate' column")
    ap.add_argument("--log", default="plates.xlsx")
    ap.add_argument("--google-key", help="service account JSON, to log to Google Sheets")
    ap.add_argument("--google-sheet", default="Number plates")
    ap.add_argument("--save", help="write an annotated image or video here")
    ap.add_argument("--keep-every", type=int, default=20, help="keep one frame in N for the background")
    ap.add_argument("--background-frames", type=int, default=50)
    a = ap.parse_args()
    access = AccessList(a.allowed)
    rec = Recogniser()
    if Path(a.source).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        img = cv2.imread(a.source)
        if img is None:
            raise SystemExit(f"Could not open {a.source}")
        for b, r in rec(img):
            print(f"{r.text or '(unreadable)'}  {r.score:.2f}  {access.decide(r)}")
            cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 190, 255), 2)
        if a.save:
            cv2.imwrite(a.save, img)
        return
    logs = [ExcelLog(a.log)] + ([GoogleSheetLog(a.google_key, a.google_sheet)] if a.google_key else [])
    live = a.source.isdigit() or "://" in a.source
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = Watcher(rec, MotionFinder(a.keep_every, a.background_frames))
    writer, i, start = None, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time() - start if live else i / fps
        confirmed, found = w.step(frame, t)
        for r in confirmed:
            decision = access.decide(r)
            for log in logs:
                log.add(r, decision, datetime.now())
            print(f"{t:7.1f}s  {r.text}  {r.score:.2f}  {decision}")
        if a.save:
            for b, _ in found:
                cv2.rectangle(frame, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 190, 255), 2)
            writer = writer or cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
            writer.write(frame)
        i += 1
    if writer:
        writer.release()


if __name__ == "__main__":
    main()
