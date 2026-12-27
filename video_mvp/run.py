"""Train, evaluate and reload a one-step video vector predictor."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import DIM, Predictor, VideoEmbedding, embed, pairs
from video import STEP, make_demo, read_video


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    pred = torch.cat([model(chunk)[:, -1] for chunk in x.split(32)])
    copy = x[:, -1]
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Non-finite predictions")
    wins = (pred-y).square().mean(-1) < (copy-y).square().mean(-1)
    stats = dict(pairs=len(y), better_than_copy=int(wins.sum().item()),
                 mse=F.mse_loss(pred, y).item(),
                 copy_mse=F.mse_loss(copy, y).item(),
                 cosine=F.cosine_similarity(pred, y).mean().item(),
                 copy_cosine=F.cosine_similarity(copy, y).mean().item(),
                 target_variance=y.var(dim=0, unbiased=False).mean().item())
    return stats, pred


def fit(model, x, y, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    model.train()
    log = []
    for step in range(1, steps+1):
        indices = torch.randint(len(y), (min(16, len(y)),), device=y.device)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x[indices])[:, -1], y[indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % 25 == 0 or step == steps:
            log.append(dict(step=step, batch_mse=loss.item()))
            print(f"step {step:4d}   mini-batch MSE {loss.item():.7f}", flush=True)
    return log


def train(args, device):
    started = time.perf_counter()
    out = args.out
    if args.command == "demo":
        args.video, args.valid = out / "train.mp4", out / "valid.mp4"
        make_demo(args.video, 120, phase=0)
        make_demo(args.valid, 60, phase=0.73)
    if args.video.samefile(args.valid):
        raise ValueError("Training and validation require separate videos")
    if args.steps < 1 or not 1 <= args.context <= 64:
        raise ValueError("steps must be positive and context must be 1..64")
    encoder = VideoEmbedding().requires_grad_(False).eval().to(device)
    predictor = Predictor(args.context).to(device)
    train_slices = read_video(args.video, args.limit)
    valid_slices = read_video(args.valid, args.limit)
    z_train = embed(encoder, train_slices, device)
    z_valid = embed(encoder, valid_slices, device)
    print(f"embeddings: train={tuple(z_train.shape)}, valid={tuple(z_valid.shape)}", flush=True)
    x, y = pairs(z_train, args.context)
    vx, vy = pairs(z_valid, args.context)
    log = fit(predictor, x, y, args.steps)
    train_metrics, _ = evaluate(predictor, x, y)
    valid_metrics, pred = evaluate(predictor, vx, vy)
    checkpoint = out / "model.pt"
    torch.save(dict(version=1, context=args.context, encoder=encoder.state_dict(),
                    predictor=predictor.state_dict()), checkpoint)
    np.savez(out / "validation.npz", embeddings=z_valid.cpu().numpy(),
             prediction=pred.cpu().numpy(), target=vy.cpu().numpy(), copy=vx[:, -1].cpu().numpy())
    write_json(out / "validation_slices.json", [s.metadata() for s in valid_slices])
    metrics = dict(demo=args.command == "demo", device=str(device), seed=args.seed,
                   steps=args.steps, context=args.context, limit=args.limit,
                   train_video=str(args.video), valid_video=str(args.valid),
                   train_shape=list(z_train.shape), valid_shape=list(z_valid.shape),
                   encoder_parameters=sum(p.numel() for p in encoder.parameters()),
                   trainable_parameters=sum(p.numel() for p in predictor.parameters()),
                   train=train_metrics, validation=valid_metrics, history=log,
                   elapsed_sec=round(time.perf_counter()-started, 3))
    if device.type == "cuda":
        metrics["gpu"] = torch.cuda.get_device_name(device)
        metrics["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device)/2**20, 2)
    # Predict the final *known* target again from a freshly decoded prefix.
    # This also tests reloading the saved weights without passing in the target.
    replay = predict(checkpoint, args.valid, len(valid_slices)-1, out, device)
    np.testing.assert_allclose(replay, pred[-1].cpu().numpy(), atol=2e-5, rtol=1e-4)
    metrics["replay_max_abs_diff"] = float(np.max(np.abs(replay - pred[-1].cpu().numpy())))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    write_json(out / "metrics.json", metrics)
    print("Checkpoint + prefix replay verified against the final held-out prediction.")


def predict(checkpoint, video, limit, out, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["version"] != 1:
        raise ValueError("Unsupported checkpoint format")
    context = state["context"]
    encoder, predictor = VideoEmbedding(), Predictor(context)
    encoder.load_state_dict(state["encoder"])
    predictor.load_state_dict(state["predictor"])
    encoder.to(device).eval()
    predictor.to(device).eval()
    slices = read_video(video, limit)
    if len(slices) < context:
        raise ValueError(f"Need at least {context} observed slices for prediction")
    z = embed(encoder, slices[-context:], device)
    with torch.no_grad():
        result = predictor(z.unsqueeze(0))[0, -1].cpu().numpy()
    if result.shape != (DIM,) or not np.isfinite(result).all():
        raise FloatingPointError("Invalid output vector")
    np.save(out / "next.npy", result)
    meta = dict(video=str(video), context=context, observed_slices=len(slices),
                target_index=len(slices), target_start_sec=float(slices[-1].start + STEP),
                vector_shape=list(result.shape), first_values=result[:6].tolist())
    write_json(out / "next.json", meta)
    print(f"Next vector {result.shape} at {meta['target_start_sec']:.6f}s -> {out / 'next.npy'}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("demo", "train", "predict"):
        p = commands.add_parser(name)
        p.add_argument("--out", type=Path, default=Path("runs") / name)
        p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        p.add_argument("--limit", type=int, default=300, help="Decode at most this many 30 Hz ticks")
        if name != "demo":
            p.add_argument("--video", type=Path, required=True)
        if name == "train":
            p.add_argument("--valid", type=Path, required=True)
        if name == "predict":
            p.add_argument("--checkpoint", type=Path, required=True)
        else:
            p.add_argument("--context", type=int, default=8)
            p.add_argument("--steps", type=int, default=150)
            p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    print(f"device={device}", flush=True)
    if args.command == "predict":
        predict(args.checkpoint, args.video, args.limit, args.out, device)
    else:
        torch.manual_seed(args.seed)
        train(args, device)


if __name__ == "__main__":
    main()
