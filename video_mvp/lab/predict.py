"""Load the published champion and run a causal prediction on a personal video."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pwsn.model import PWSN, STEPS, DIM, HZ, CONTEXT
from pwsn.train import sha
from .data import decode, LAB
from .model import Stream


def load_best(folder):
    info = json.loads((folder/"latest.json").read_text(encoding="utf8"))
    path = folder/"best.pt"
    if sha(path)!=info["best_sha256"]:
        raise ValueError("The checkpoint and report do not match")
    ckpt = torch.load(path,map_location="cpu",weights_only=True)
    net = {"stream":lambda:Stream(ckpt.get("nodes")),"pwsn4":PWSN}[ckpt["kind"]]()
    if isinstance(net,Stream):
        # Before per-horizon calibration, all weight went to the stream.
        ckpt["state"].setdefault("blend",net.blend.clone())
    net.load_state_dict(ckpt["state"],strict=True)
    return net.eval(),info


@torch.inference_mode()
def forecast(net, rgb, pcm, detail, chunk=24):
    if len(rgb)<CONTEXT or chunk<1:
        raise ValueError("Need at least 8 ticks and a positive chunk size")
    z = net.encode(rgb,pcm)
    if isinstance(net,Stream):
        ticks = torch.cat((z,detail.flatten(1)),-1).unsqueeze(0)
        state = None
        for i in range(0,len(z)-CONTEXT+1,chunk):
            pred,state = net(ticks[:,i:i+chunk+CONTEXT-1],state)
        result = pred[0,-1]
    else:
        result = net.from_history(z[-CONTEXT:][None])[0]
    if result.shape!=(len(STEPS),DIM) or not torch.isfinite(result).all():
        raise ValueError("Invalid output")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",type=Path,required=True)
    parser.add_argument("--folder",type=Path,default=LAB/"cloud")
    parser.add_argument("--out",type=Path,default=LAB/"forecast")
    parser.add_argument("--limit",type=int,default=300)
    args = parser.parse_args()
    torch.set_num_threads(2)
    net,info = load_best(args.folder)
    rgb,pcm,detail = decode(args.video,args.limit)
    pred = forecast(net,rgb,pcm,detail)
    args.out.mkdir(parents=True,exist_ok=True)
    np.save(args.out/"forecast.npy",pred.numpy(),allow_pickle=False)
    meta = dict(model=info["best"],sha256=info["best_sha256"],observed=len(rgb),
                horizons=STEPS,seconds=[h/HZ for h in STEPS],shape=list(pred.shape))
    (args.out/"forecast.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(meta)
    print("Saved",args.out/"forecast.npy")


if __name__=="__main__":
    main()
