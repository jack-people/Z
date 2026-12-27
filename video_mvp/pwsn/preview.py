"""Evaluate a local clip against its real future and save a standalone HTML replay."""
import argparse
import json
from pathlib import Path
import webbrowser

import numpy as np
import torch

from video import read_video
from v2.data import arrays
from v2.predict import inputs, load_model
from .evaluate import roll
from .model import CONTEXT, STEPS
from .predict import load
from .review import b64
from .train import OUT, V2_FILE, WEIGHTS, sha


@torch.inference_mode()
def preview(video, out, limit=300):
    if not WEIGHTS.is_file() or not V2_FILE.is_file():
        raise FileNotFoundError("需要 runs/pwsn/pwsn4.pt 和 runs/v2/video_v2.pt 两份本地权重")
    print("读取视频", video.name, flush=True)
    samples = read_video(video, limit)
    if len(samples) < CONTEXT + max(STEPS):
        raise ValueError("对照真实未来需要至少 38 片，请选用 1.3 秒以上的视频。")
    clip = arrays(samples)
    model, old = load(), load_model(V2_FILE)
    r, p = inputs(clip)
    z = model.encode(r, p)
    torch.testing.assert_close(z, old.encode(r, p), rtol=0, atol=0)
    history = z.unfold(0, CONTEXT, 1).transpose(1, 2)[:-1].contiguous()
    print(f"运行 PWSN-4 和 V2，共 {len(history)} 个历史窗口…", flush=True)
    batches = []
    for x in history.split(48):
        pred, _, _, fusion, regions, _, _ = model.predict_code(x)
        batches.append((pred, roll(old, x), fusion, regions))
    pred, baseline, fusion, regions = [torch.cat(group) for group in zip(*batches)]
    if not (torch.isfinite(pred).all() and torch.isfinite(baseline).all()):
        raise ValueError("推理结果包含非有限数值，无法做有效对比。")
    scores, errors = {}, []
    for j, step in enumerate(STEPS):
        target = z[CONTEXT-1+step:]
        n = len(target)
        methods = dict(pwsn=pred[:,j], v2=baseline[:,j], copy=history[:,-1],
                       mean8=history.mean(1), v2_once=baseline[:,0])
        losses = {k: (v[:n].double()-target).square().mean(1) for k,v in methods.items()}
        row = {k: float(err.mean()) for k,err in losses.items()}
        row["n"] = n
        row["wins"] = int((losses["pwsn"] < losses["v2"]).sum())
        for k in ("v2", "copy"):
            row["gain_"+k] = 100*(1-row["pwsn"]/row[k]) if row[k] > 0 else None
        scores[step] = row
        errors.append(torch.stack([losses["pwsn"], losses["v2"]], 1).tolist())
        print(f"+{step:2} 片   {n:3} 次   PWSN-4 {row['pwsn']:.8g}   V2 {row['v2']:.8g}")
    item = dict(name=video.name, key="local", start=float(clip["time"][0]),
                audio=bool(clip["pcm"].shape[1]), fresh=False, scores=scores, errors=errors,
                z=b64(z.numpy()), pred=b64(pred.numpy()), v2=b64(baseline.numpy()),
                fusion=fusion.tolist(), region=regions.tolist())
    packet = dict(local=True, items=[item], hash=sha(WEIGHTS)[:16],
                  totals=dict(all={h:dict(full=a) for h,a in scores.items()}),
                  offset=model.encoder.rgb_mean.tolist(), basis=model.encoder.rgb_basis.tolist())
    template = Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    payload = json.dumps(packet, allow_nan=False, separators=(",",":")).replace("<",r"\u003c")
    out.mkdir(parents=True, exist_ok=True)
    page = out/"index.html"
    page.write_text(template.replace("__PACKET__", payload), encoding="utf-8")
    summary = dict(video=video.name, ticks=len(samples), scores=scores)
    (out/"metrics.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print("测试报告", page.resolve())
    return page


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--video", type=Path, required=True)
    args.add_argument("--out", type=Path, default=OUT/"preview")
    args.add_argument("--limit", type=int, default=300)
    args.add_argument("--no-open", action="store_true")
    opt = args.parse_args()
    torch.set_num_threads(2)
    try:
        page = preview(opt.video, opt.out, opt.limit)
    except (OSError, ValueError) as exc:
        args.error(str(exc))
    if not opt.no_open:
        webbrowser.open(page.resolve().as_uri())


if __name__ == "__main__":
    main()
