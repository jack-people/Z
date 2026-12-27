"""Recalculate held-out errors independently from saved arrays. No GPU needed."""
from pathlib import Path
import csv
import json
from hashlib import sha256

import numpy as np

OUT = Path(__file__).resolve().parent / "runs" / "real"


def main():
    d = json.loads((OUT/"metrics.json").read_text(encoding="utf-8"))
    with (OUT/"errors.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    archives = np.load(OUT/"vectors.npz")
    assert d["demo_sha256"] == sha256((OUT.parent/"demo"/"model.pt").read_bytes()).hexdigest()
    n = d["ticks"] - d["context"]
    assert len(rows) == len(d["clips"])*n*2
    for mode in ["native", "visual"]:
        records = []
        identities = []
        queries = []
        for key, clip in d["clips"].items():
            assert sha256((OUT/"sources"/(key+".webm")).read_bytes()).hexdigest() == clip["sha256"]
            r = [row for row in rows if row["mode"] == mode and row["held_out"] == key]
            assert len(r) == n
            assert [int(x["target_tick"]) for x in r] == list(range(
                clip["first_tick"]+d["context"], clip["first_tick"]+d["ticks"]))
            values = {field: np.array([float(row[field]) for row in r]) for field in r[0]
                      if field not in {"held_out", "mode"}}
            z = archives[f"{mode}_{key}_z"]
            pred = archives[f"{mode}_{key}_prediction42"]
            assert z.shape == (300,512) and pred.shape == (n,512)
            identities.append(z[:90].mean(axis=0))
            queries.append(z[-90:])
            assert np.isfinite(z).all() and np.isfinite(pred).all()
            np.testing.assert_allclose(values["copy"], np.mean((z[8:]-z[7:-1])**2, 1))
            np.testing.assert_allclose(values["seed42"], np.mean((z[8:]-pred)**2, 1))
            np.testing.assert_allclose(values["real"],
                                       np.mean([values[f"seed{s}"] for s in d["seeds"]], 0),
                                       rtol=1e-6)
            assert values["top25"].sum() == n//4
            if mode == "visual" or not clip["audio"]:
                assert values["copy"][values["rgb_mse"] == 0].max(initial=0) < 1e-9
            records.append(values)
        proto = np.stack(identities)
        proto /= np.linalg.norm(proto, axis=1, keepdims=True)
        for i, info in enumerate(d["clips"].values()):
            assert (np.argmax(queries[i] @ proto.T, axis=1) == i).sum() == info[mode]["hits"]
        all_values = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
        for group, mask in (("all", all_values["rgb_mse"] >= 0),
                            ("changed", all_values["rgb_mse"] > 0),
                            ("repeated", all_values["rgb_mse"] == 0),
                            ("top25", all_values["top25"] == 1)):
            stats = d["totals"][mode][group]
            assert mask.sum() == stats["n"]
            for key in ["copy","demo","real","mean8","repeat8","seed42","seed43","seed44"]:
                np.testing.assert_allclose(stats[key], all_values[key][mask].mean(), atol=1e-12)
        print(mode, "verified", len(records)*n, "pairs")
    archives.close()
    print("Sources, checkpoint, clip identities, targets, per-seed aggregation and subgroup metrics OK")


if __name__ == "__main__":
    main()
