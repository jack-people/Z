"""Bind every local cache to a verified original. The portable bundle may omit WebMs."""
import hashlib
import json
from v2.data import BASE, CACHE, DEV, TEST, sources
from .fetch import FRESH

INDEX = BASE / "runs/pwsn/cache_index.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, key, meta):
    hashes = json.loads(INDEX.read_text(encoding="utf8"))[key]
    original = root/(key+".webm")
    if hashes["source"] != meta["sha256"] or (original.exists() and digest(original) != hashes["source"]):
        raise ValueError("Original video mismatch: " + key)
    if digest(CACHE/(key+".npz")) != hashes["cache"]:
        raise ValueError("Cached input mismatch: " + key)


if __name__=="__main__":
    import numpy as np
    files = {}
    for folder in (DEV, TEST, FRESH):
        for k, meta in sources(folder).items():
            path = CACHE/(k+".npz")
            assert k not in files and digest(folder/(k+".webm")) == meta["sha256"]
            with np.load(path) as arr:
                assert str(arr["sha256"]) == meta["sha256"]
                files[k] = dict(source=meta["sha256"],cache=digest(path),ticks=len(arr["time"]))
    assert len(files) == len({row["source"] for row in files.values()}) == 16
    INDEX.write_text(json.dumps(files,indent=2),encoding="utf8")
    print("Verified and indexed 16 video files and their caches.")
