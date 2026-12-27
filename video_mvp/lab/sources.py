"""Only use named, digest-verified public inputs, including on cache hits."""
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from fetch_real import BASE, SOURCES
from pwsn.fetch import CLIPS
from v2.fetch_test import HELD_OUT

ROOT = Path(__file__).resolve().parents[1] / "runs"
CACHE = ROOT / "lab" / "sources"
SPLITS = {"train": SOURCES, "validation": HELD_OUT, "audit": CLIPS}
HASHES = json.loads(Path(__file__).with_name("sha256.json").read_text())
ORIGINALS = dict(train="real", validation="v2", audit="pwsn")


def verified(split, name):
    if name not in SPLITS[split]:
        raise ValueError(name)
    for root in (CACHE, ROOT / ORIGINALS[split] / "sources"):
        path = root / (name + ".webm")
        if path.exists() and sha256(path.read_bytes()).hexdigest() == HASHES[name]:
            return path
    raise FileNotFoundError(f"Missing or changed fixture {name}, run python -m lab.sources")


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    previous = 0
    for split, entries in SPLITS.items():
        for name, (_, _, suffix) in entries.items():
            try:
                verified(split, name)
            except FileNotFoundError:
                req = Request(BASE + suffix, headers={
                    "User-Agent": "PWSN-Benchmark/1.0 (https://github.com/jack-people/Z)"})
                for retry in range(3):
                    time.sleep(max(0, previous + 22 - time.monotonic()))
                    previous = time.monotonic()
                    try:
                        with urlopen(req, timeout=45) as response:
                            data = response.read(40_000_001)
                        break
                    except OSError as error:
                        if retry == 2 or (isinstance(error, HTTPError) and error.code in (403, 404)):
                            raise
                        print(name, error, flush=True)
                        delay = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
                        if delay.isdigit() and int(delay) > 120:
                            raise
                        time.sleep(max(25*(retry+1), int(delay) if delay.isdigit() else 0))
                if sha256(data).hexdigest() != HASHES[name]:
                    raise ValueError(f"Source changed: {name}")
                (CACHE / (name + ".webm")).write_bytes(data)
            print(split, name, "verified", flush=True)


if __name__ == "__main__":
    main()
