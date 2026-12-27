"""Run inference with the exact saved V2 weights. No network access needed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from .data import OUT, arrays
from .model import VideoPredictor, CONTEXT, M
from video import read_video, STEP


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 2:
        raise ValueError("Use the V2 checkpoint")
    m = VideoPredictor()
    m.load_state_dict(checkpoint["state"],strict=True)
    return m.eval()


def inputs(data):
    pcm = data["pcm"]
    if pcm.shape[-1] == 0:
        pcm = np.zeros((len(pcm),M), np.int16)
    return torch.from_numpy(data["rgb"].copy()), torch.from_numpy(pcm.copy())


@torch.no_grad()
def export(model, out):
    # Export input transform, fitted embedding, predictor and diagnostic decoder.
    rgb = torch.randint(0,256,(1,CONTEXT,24,32,3),dtype=torch.uint8)
    pcm = torch.randint(-2000,2001,(1,CONTEXT,400),dtype=torch.int16)
    traced = torch.jit.trace_module(model, {"forward":(rgb,pcm),
        "encode": (rgb[0],pcm[0]), "decode":(torch.zeros(1,512),)})
    traced.save(str(out))
    probe = torch.jit.load(str(out), map_location="cpu").eval()
    r,p = rgb.repeat(3,1,1,1,1),pcm.repeat(3,1,1)
    torch.testing.assert_close(probe(r,p),model(r,p),rtol=1e-4,atol=1e-6)
    print("Export checked:", out)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=OUT/"video_v2.pt")
    parser.add_argument("--video",type=Path)
    parser.add_argument("--limit",type=int,default=300,help="Observed prefix, in 30 Hz ticks")
    parser.add_argument("--out",type=Path,default=OUT/"prediction")
    parser.add_argument("--export",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = load_model(args.model)
    if args.export:
        export(model,args.model.with_suffix(".ts"))
        if args.video is None:
            return
    if not args.video:
        parser.error("--video is required")
    if not CONTEXT <= args.limit <= 1800:
        parser.error("--limit needs to be 8..1800")
    clip = read_video(args.video,args.limit)
    if len(clip) < CONTEXT:
        parser.error("This video is too short: at least 8 ticks required")
    r,a = inputs(arrays(clip[-CONTEXT:]))
    z = model.encode(r,a)
    pred = model(r.unsqueeze(0),a.unsqueeze(0))
    if pred.shape != (1,512) or not torch.isfinite(pred).all():
        raise RuntimeError("Invalid next vector")
    frame,bands = model.decode(pred)
    # Optional display only: carry the unencoded spatial detail from the last input.
    # The predicted 512-vector and all primary benchmark scores remain unchanged.
    detail = r[-1].float()/255. - model.decode(z[-1:])[0][0]
    args.out.mkdir(exist_ok=True,parents=True)
    np.save(args.out/"next.npy",pred[0].numpy())
    np.savez(args.out/"context.npz",history=z.numpy(),next_rgb=frame[0].clamp(0,1).numpy(),
             detail_preview=(frame[0]+detail).clamp(0,1).numpy(),
             next_mel=bands[0].clamp(0,1).numpy())
    meta = dict(input=str(args.video),model_sha256=sha256(args.model.read_bytes()).hexdigest(),
                observed=len(clip),context=CONTEXT,target_tick=len(clip),
                target_sec=float(clip[-1].start+STEP),shape=[512],preview=pred[0,:8].tolist())
    (args.out/"next.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Observed",len(clip),"ticks. Next 512-vector at",round(meta["target_sec"],6),"s")
    print("Saved:", args.out/"next.npy")


if __name__ == "__main__":
    main()
