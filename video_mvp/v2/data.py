"""Datasets are kept separate by original source, before making any windows."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from video import read_video, unpack, HEIGHT, WIDTH, SAMPLES

BASE = Path(__file__).resolve().parents[1]
DEV = BASE / "runs/real/sources"
OUT = BASE / "runs/v2"
TEST = OUT / "sources"
CACHE = OUT / "cache"


def arrays(slices):
    frames, audio = zip(*(unpack(s.payload) for s in slices))
    rgb = np.frombuffer(b"".join(frames), "u1").reshape(len(slices), HEIGHT, WIDTH, 3)
    pcm = np.frombuffer(b"".join(audio), "<i2").reshape(len(slices), -1)
    assert pcm.shape[1] in (0, SAMPLES)
    return dict(rgb=rgb, pcm=pcm, pts=np.array([float(s.frame_pts) for s in slices]),
                time=np.array([float(s.start) for s in slices]))


def sources(root):
    return json.loads((root / "sources.json").read_text(encoding="utf-8"))


def prepare(root):
    CACHE.mkdir(exist_ok=True, parents=True)
    for name, meta in sources(root).items():
        path = root/(name+".webm")
        digest = sha256(path.read_bytes()).hexdigest()
        assert digest == meta["sha256"]
        cache = CACHE/(name+".npz")
        if cache.exists():
            with np.load(cache) as old:
                if str(old["sha256"]) == digest:
                    continue
        data = arrays(read_video(path, 1800))
        np.savez(cache, **data, sha256=digest)
        print(name, data["rgb"].shape, data["pcm"].shape, flush=True)


def load_data(root=DEV, center=None):
    result = {}
    for name, meta in sources(root).items():
        with np.load(CACHE/(name+".npz")) as a:
            if str(a["sha256"]) != meta["sha256"]:
                raise ValueError("Stale cache")
            n = len(a["time"])
            if center and center > n:
                raise ValueError(f"{name} shorter than requested")
            start = (n-center)//2 if center else 0
            stop = start + center if center else n
            result[name] = {k: a[k][start:stop] for k in ("rgb","pcm","pts","time")}
    return result


if __name__ == "__main__":
    prepare(TEST if "--test" in sys.argv else DEV)
