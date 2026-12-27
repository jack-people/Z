"""Fetch six CC0 field recordings for the real-video benchmark, with a local manifest."""
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent / "runs" / "real" / "sources"
SOURCES = {
    "dragon": ("中国水龙", "InspiredImages", "7/7a/Water_Dragon_-_3779.webm"),
    "road": ("柏林高速公路", "LarsMueller", "b/b7/Berlin_Bundesautobahn_100_2026-03-25_mov03.webm"),
    "rain": ("雨夜窗景", "slavikfi", "9/95/Raindrops_against_the_window_in_the_night_city%2C_Las_Palmas.webm"),
    "bird": ("蓝山雀", "jlaswilson", "8/8c/Curious_Little_Bird_Looking_at_a_Camera.webm"),
    "larva": ("斑蝶幼虫", "fififum", "a/af/Caterpillar_%28Danaus_chrysippus%29.webm"),
    "train": ("列车进站", "Train_video", "9/97/DB_Regio_442777_in_February_2017.webm"),
}
BASE = "https://upload.wikimedia.org/wikipedia/commons/"


def fetch(root, sources):
    root.mkdir(exist_ok=True, parents=True)
    manifest = {}
    previous = 0
    for name, (title, author, suffix) in sources.items():
        path = root / (name + ".webm")
        url = BASE + suffix
        try:
            if not path.exists():
                req = Request(url, headers={"User-Agent": "VideoEmbeddingExperiment/1.0 (local; educational benchmark)"})
                time.sleep(max(0, previous + 22 - time.monotonic()))
                previous = time.monotonic()
                with urlopen(req, timeout=35) as r:
                    data = r.read(40_000_001)
                    if not data.startswith(bytes.fromhex("1a45dfa3")) or len(data) > 40_000_000:
                        raise ValueError("invalid WebM or larger than expected")
                    if r.getheader("Content-Length") and int(r.getheader("Content-Length")) != len(data):
                        raise ValueError("incomplete file")
                path.write_bytes(data)
            data = path.read_bytes()
            manifest[name] = dict(title=title, author=author, url=url, license="CC0-1.0",
                                  page="https://commons.wikimedia.org/wiki/File:" + suffix.split("/")[-1],
                                  sha256=sha256(data).hexdigest(), size=len(data))
            print(name, len(data), flush=True)
        except HTTPError as exc:
            print(name, exc, exc.headers.get("Retry-After"), flush=True)
            if exc.code == 429:
                break
        except (ValueError, OSError) as exc:
            print(name, exc, flush=True)
            if not manifest and "timed out" in str(exc):
                raise SystemExit("Connection timed out")
    (root / "sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if len(manifest) < len(sources):
        raise SystemExit("Not all sources available")


def main():
    fetch(ROOT, SOURCES)


if __name__ == "__main__":
    main()
