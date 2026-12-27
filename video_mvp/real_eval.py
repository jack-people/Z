"""Real-video benchmark for the unchanged video_mvp model. Run from video_mvp."""
from contextlib import redirect_stdout
import csv
from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import av
import numpy as np
import torch

from fetch_real import ROOT, SOURCES
from model import Predictor, VideoEmbedding, embed, pairs
from run import evaluate, fit, write_json
from video import pack, read_video, unpack

OUT = ROOT.parent
DEMO = OUT.parent / "demo" / "model.pt"
SEEDS = (42, 43, 44)
LENGTH, CONTEXT, STEPS = 300, 8, 150
N = LENGTH - CONTEXT
MODES = ("native", "visual")


def ranks(x):
    # Average tied ranks, zero-based.
    _, index, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (1 + counts) / 2)[index]


def rho(x, y):
    a, b = ranks(x), ranks(y)
    if not len(x) or not a.std() or not b.std():
        return None
    return float(np.corrcoef(a, b)[0, 1])


def norm(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def hits(vectors):
    # Separate gallery and query periods by four seconds, never near-duplicate neighbors.
    prototypes = norm(np.stack([v[:90].mean(0) for v in vectors]))
    return [int((np.argmax(norm(v[-90:]) @ prototypes.T, axis=1) == i).sum())
            for i, v in enumerate(vectors)]


def mse(u, v):
    return np.square(u - v).mean(-1)


def describe(z, rgb):
    z = z.astype(np.float64)
    movement = mse(rgb[1:], rgb[:-1])
    distance = mse(z[1:], z[:-1])
    mask = movement > 0
    near_mask = mask[:LENGTH-30]
    near = distance[:LENGTH-30][near_mask]
    far = mse(z[30:], z[:-30])[near_mask]
    return dict(variance=float(z.var(axis=0).mean()),
                changed_pairs=int(mask.sum()), movement_rho=rho(movement[mask], distance[mask]),
                near_beats_far=float((near < far).mean()), near_count=len(near),
                near_mse=float(near.mean()), far_mse=float(far.mean()))


def load_inputs(encoder, device):
    manifest = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    if set(manifest) != set(SOURCES) or len(set(m["sha256"] for m in manifest.values())) != len(SOURCES):
        raise ValueError("Run fetch_real.py first; expected six distinct sources")
    clips, rgb, vectors = {}, {}, {m: {} for m in MODES}
    for name in SOURCES:
        path = ROOT / (name + ".webm")
        if sha256(path.read_bytes()).hexdigest() != manifest[name]["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        with av.open(str(path)) as src:
            fps = float(src.streams.video[0].average_rate)
            has_audio = bool(src.streams.audio)
        slices = read_video(path, limit=1800)
        start = (len(slices)-LENGTH)//2
        if start < 0:
            raise ValueError(f"Need ten seconds of video: {path}")
        window = slices[start:start+LENGTH]
        assert all(s.frame_pts <= s.start for s in window)
        raw = [unpack(s.payload)[0] for s in window]
        rgb[name] = np.stack([np.frombuffer(frame, dtype=np.uint8) for frame in raw]).astype(np.float32)
        native = embed(encoder, window, device)
        visual = native
        if has_audio:
            visual = embed(encoder, [replace(s, payload=pack(frame))
                                      for s, frame in zip(window, raw)], device)
        vectors["native"][name] = native
        vectors["visual"][name] = visual
        clips[name] = dict(**manifest[name], fps=fps, audio=has_audio, first_tick=start,
                           start_sec=float(window[0].start), total_ticks=len(slices),
                           unique_pts=len(set(s.frame_pts for s in window)))
        print(name, "start", start, "fps", fps, "audio", has_audio, flush=True)
    rgb_hits = hits(list(rgb.values()))
    for mode in MODES:
        values = [v.cpu().numpy() for v in vectors[mode].values()]
        correct = hits(values)
        for i, name in enumerate(clips):
            clips[name]["rgb_hits"] = rgb_hits[i]
            clips[name][mode] = dict(hits=correct[i], **describe(values[i], rgb[name]))
    return clips, rgb, vectors


def folds(data, test):
    # Build pairs before pooling to keep each context and target in a single clip.
    train_names = [k for k in data if k != test]
    train_x, train_y = zip(*(pairs(data[k], CONTEXT) for k in train_names))
    return torch.cat(train_x), torch.cat(train_y), *pairs(data[test], CONTEXT)


def forecast_one(data, name, demo, device, store, tag):
    x, y, vx, vy = folds(data, name)
    assert x.shape[0] == (len(SOURCES) - 1) * N and len(vy) == N
    target = vy.cpu().numpy()
    store[tag+"_z"] = data[name].cpu().numpy()
    _, direct = evaluate(demo, vx, vy)
    results = dict(copy=mse(vx[:, -1].cpu().numpy(), target),
                   mean8=mse(vx.mean(1).cpu().numpy(), target),
                   demo=mse(direct.cpu().numpy(), target))
    errors, no_history, train_errors = [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Predictor(CONTEXT).to(device)
        with redirect_stdout(io.StringIO()):
            fit(net, x, y, STEPS)
        train_errors.append(evaluate(net, x, y)[0]["mse"])
        _, pred = evaluate(net, vx, vy)
        # Keep the present vector but remove the preceding trajectory.
        _, repeated = evaluate(net, vx[:, -1:].expand_as(vx), vy)
        errors.append(mse(pred.cpu().numpy(), target))
        no_history.append(mse(repeated.cpu().numpy(), target))
        if seed == SEEDS[0]:
            store[tag+"_prediction42"] = pred.cpu().numpy()
    for seed, err in zip(SEEDS, errors):
        results[f"seed{seed}"] = err
    # Average the errors of independent runs, not the predictions.
    results["real"] = np.mean(errors, axis=0)
    results["repeat8"] = np.mean(no_history, axis=0)
    if not all(np.isfinite(v).all() for v in results.values()):
        raise FloatingPointError(name)
    return results, float(np.mean(train_errors))


def masks_for(rgb):
    difference = mse(rgb[CONTEXT:], rgb[CONTEXT-1:-1])
    top = np.zeros(N, bool)
    top[np.argsort(-difference, kind="stable")[:N//4]] = True
    return difference, dict(all=np.ones(N, bool), changed=difference > 0,
                            repeated=difference == 0, top25=top)


def summary(errors, mask):
    if not mask.any():
        return dict(n=0)
    stats = {k: float(v[mask].mean(dtype=np.float64)) for k, v in errors.items()}
    stats.update(n=int(mask.sum()), wins=int((errors["real"][mask] < errors["copy"][mask]).sum()))
    for k in ["demo", "real", "mean8", "repeat8"]:
        stats[k+"_gain_pct"] = (100*(1-stats[k]/stats["copy"])) if stats["copy"] else None
    return stats


def main():
    start = time.perf_counter()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(DEMO, map_location="cpu", weights_only=True)
    assert ckpt["context"] == CONTEXT and ckpt["version"] == 1
    enc, demo = VideoEmbedding(), Predictor(CONTEXT)
    enc.load_state_dict(ckpt["encoder"])
    demo.load_state_dict(ckpt["predictor"])
    enc.to(device).requires_grad_(False).eval()
    demo.to(device).requires_grad_(False).eval()
    clips, rgb, vectors = load_inputs(enc, device)
    data = dict(device=str(device), demo_sha256=sha256(DEMO.read_bytes()).hexdigest(),
                ticks=LENGTH, context=CONTEXT, seeds=SEEDS, steps=STEPS, clips=clips, totals={})
    rows, store = [], {}
    for mode in MODES:
        combined, categories = {}, {}
        for name, record in clips.items():
            err, training = forecast_one(vectors[mode], name, demo, device, store, mode+"_"+name)
            diff, masks = masks_for(rgb[name])
            stats = record[mode]
            stats["train_mse"] = training
            for key, mask in masks.items():
                stats[key] = summary(err, mask)
                categories.setdefault(key, []).append(mask)
            for key, vec in err.items():
                combined.setdefault(key, []).append(vec)
            for i in range(N):
                rows.append(dict(mode=mode, held_out=name, target_tick=record["first_tick"]+CONTEXT+i,
                                 rgb_mse=float(diff[i]), top25=int(masks["top25"][i]),
                                 **{key: float(vec[i]) for key, vec in err.items()}))
            print(mode, name, {k: round(stats["all"][k],6) for k in
                               ("copy", "demo", "real", "mean8", "real_gain_pct")}, flush=True)
        pooled = {key: np.concatenate(vec) for key, vec in combined.items()}
        data["totals"][mode] = {key: summary(pooled, np.concatenate(mask))
                                 for key, mask in categories.items()}
    data["elapsed_s"] = round(time.perf_counter()-start, 2)
    if device.type == "cuda":
        data.update(gpu=torch.cuda.get_device_name(), peak_tensor_MiB=torch.cuda.max_memory_allocated()/2**20)
    with (OUT / "errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(OUT / "vectors.npz", **store)
    write_json(OUT / "metrics.json", data)
    print(json.dumps(data["totals"], indent=2), "seconds", data["elapsed_s"])


if __name__ == "__main__":
    main()
