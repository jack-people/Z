"""Aligned side channel for the existing causal 512-D prediction target."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pwsn.train import train_clips
from v2.data import arrays
from v2.predict import inputs
from v2.train import fit
from video import read_video
from .sources import verified, ROOT, SPLITS, HASHES

LAB = ROOT / "lab"
BASE = LAB / "reference"
TICKS = 300
DETAIL = 15


def pyramid(frame):
    # Preserve aspect ratio. Mask padding before pooling so grid cells align
    # with V2's full-frame 6 x 8 grid, even on a portrait source.
    scale = min(192 / frame.width, 108 / frame.height)
    w, h = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
    rgb = frame.reformat(width=w, height=h, format="rgb24").to_ndarray()
    plane = torch.zeros(1, 3, 108, 192)
    x, y = (192-w)//2, (108-h)//2
    plane[0, :3, y:y+h, x:x+w] = torch.from_numpy(rgb).permute(2,0,1).float()/255
    crop = plane[:, :3, y:y+h, x:x+w]
    fine = F.adaptive_avg_pool2d(crop, (12,16))
    fine = fine.reshape(3,6,2,8,2).permute(1,3,0,2,4).reshape(48,12)
    contrast = (F.adaptive_avg_pool2d(crop.square(), (6,8))
                - F.adaptive_avg_pool2d(crop, (6,8)).square()).clamp_min(0).sqrt()
    return torch.cat((fine, contrast.reshape(3,48).T), -1)


def decode(path, limit=TICKS):
    detail = []
    def collect(index, frame):
        detail.append(pyramid(frame))
    slices = read_video(path, limit, on_tick=collect)
    rgb, pcm = inputs(arrays(slices))
    return rgb, pcm, torch.stack(detail)


def prepare():
    # One fixed, short cohort for CI. Neither validation nor audit is used
    # to fit PCA, the V2 temporal filter, or the PWSN-4 reference.
    BASE.mkdir(parents=True, exist_ok=True)
    train = {}
    for name in SPLITS["train"]:
        rgb, pcm = inputs(arrays(read_video(verified("train", name), TICKS)))
        train[name] = (rgb, pcm)
    v2, info = fit(train, "cpu")
    path = BASE / "video_v2.pt"
    torch.save(dict(version=2, state=v2.state_dict(), info=info), path)
    clips = {k: dict(rgb=r.numpy(), pcm=p.numpy()) for k, (r,p) in train.items()}
    train_clips(clips, {k:dict(sha256=HASHES[k]) for k in train}, path, BASE)


def shard(split, name, v2, cache):
    source = verified(split, name)
    path = Path(cache) / (name+".npy")
    if not path.exists():
        print("Encoding",split,name,flush=True)
        rgb, pcm, detail = decode(source)
        if len(rgb) != TICKS:
            raise ValueError(f"Insufficient footage: {name}")
        with torch.no_grad():
            device = v2.times.device
            z = v2.encode(rgb.to(device), pcm.to(device)).cpu()
        packed = torch.cat((z, detail.flatten(1)), -1)
        np.save(path, packed.numpy(), allow_pickle=False)
    return np.load(path, mmap_mode="r", allow_pickle=False)


if __name__ == "__main__":
    torch.set_num_threads(2)
    prepare()
