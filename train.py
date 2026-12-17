"""Train either network on generated images and export it to ONNX.

    python train.py plate            # finds plates in a scene (1 class)
    python train.py reader           # reads a cropped plate (105 classes)

To train on your own photographs, pass --data with a YOLO-format folder:
images/*.jpg and labels/*.txt (class cx cy w h, all 0..1). Real images are then
mixed half and half with generated ones.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from anpr.detect import letterbox
from anpr.synth import GlyphBank, degrade, plate_sample, scene_sample
from anpr.tinydet import TinyDet, detection_loss

TASKS = {"plate": dict(nc=1, size=(320, 256), steps=1800, batch=16, width=12),
         "reader": dict(nc=105, size=(224, 128), steps=3200, batch=32, width=16)}


class Stream(IterableDataset):
    def __init__(self, task, size, seed, data=None, handwriting=None):
        self.task, self.size, self.seed = task, size, seed
        self.files = sorted(Path(data, "images").glob("*.*")) if data else []
        self.handwriting = handwriting

    def real(self, rng):
        f = self.files[rng.integers(len(self.files))]
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        out, s, dx, dy = letterbox(img, self.size)
        lab = f.parent.parent / "labels" / (f.stem + ".txt")
        rows = np.loadtxt(lab, ndmin=2, dtype=np.float32) if lab.exists() and lab.stat().st_size else np.zeros((0, 5), np.float32)
        c, cx, cy, bw, bh = rows.T
        b = np.stack([c, (cx - bw / 2) * w * s + dx, (cy - bh / 2) * h * s + dy,
                      (cx + bw / 2) * w * s + dx, (cy + bh / 2) * h * s + dy], 1)
        return degrade(out, rng, .5), b.astype(np.float32)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        cv2.setNumThreads(1)
        bank = GlyphBank(self.handwriting)
        while True:
            if self.files and rng.random() < .5:
                img, boxes = self.real(rng)
            else:
                img, boxes = (scene_sample if self.task == "plate" else plate_sample)(bank, rng, self.size)[:2]
            yield torch.from_numpy(img[..., ::-1].transpose(2, 0, 1).copy()), torch.from_numpy(boxes)


def collate(batch):
    return torch.stack([b[0] for b in batch]).float() / 255, [b[1] for b in batch]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--data", help="folder of real images in YOLO format")
    ap.add_argument("--handwriting", help="folder of real character images, one subfolder per class")
    ap.add_argument("--resume", help="start from this .pt file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    t = TASKS[a.task]
    steps, batch, (W, H) = a.steps or t["steps"], a.batch or t["batch"], t["size"]
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    net = TinyDet(t["nc"], t["width"])
    if a.resume:
        net.load_state_dict(torch.load(a.resume, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=.1)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.998), use_buffers=True)
    data = iter(DataLoader(Stream(a.task, (W, H), a.seed + 100, a.data, a.handwriting), batch, collate_fn=collate, num_workers=a.workers))
    out = Path("models"); out.mkdir(exist_ok=True)
    avg, t0 = np.zeros(3), time.time()
    log = open(out / f"{a.task}_loss.csv", "w"); log.write("step,objectness,box,class\n")
    for step in range(1, steps + 1):
        x, y = next(data)
        parts = detection_loss(net(x), y)
        loss = parts[0] + 2 * parts[1] + parts[2]
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sched.step(); ema.update_parameters(net)
        avg += [float(p.detach()) for p in parts]
        if step % 50 == 0:
            avg /= 50
            log.write(f"{step},{avg[0]:.4f},{avg[1]:.4f},{avg[2]:.4f}\n"); log.flush()
            print(f"{step}/{steps}  objectness {avg[0]:.3f}  box {avg[1]:.3f}  class {avg[2]:.3f}  {time.time() - t0:.0f}s", flush=True)
            avg[:] = 0
        if step % 500 == 0 or step == steps:
            save(ema.module, out / a.task, (W, H))


def save(net, path, size):
    net.eval()
    torch.save(net.state_dict(), f"{path}.pt")
    torch.onnx.export(net, torch.zeros(1, 3, size[1], size[0]), f"{path}.onnx", input_names=["image"],
                      output_names=["grid"], opset_version=17, dynamo=False)


if __name__ == "__main__":
    main()
