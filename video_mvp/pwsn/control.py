"""Complement inference masking with a separately trained direct local predictor."""
import json
import time

import numpy as np
import torch
from torch import nn

from .model import PWSN, WIDTH, STEPS, CONTEXT
from .train import (V2_FILE, WEIGHTS, OUT, Anchor, inputs, load_data, load_v2,
                    save_json, scaled_errors, sha, windows)
from v2.data import DEV


class NoContext(nn.Module):
    def forward(self, x, times, ablate=-1):
        z = x.new_zeros(len(x), WIDTH)
        return z, z[:,None].expand(-1,3,-1), None, None, None, None


def load_local(path=OUT/"local_head.pt"):
    net = PWSN(load_v2(V2_FILE))
    net.backbone = NoContext()
    net.predictor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False)


def fit(device):
    torch.manual_seed(42)
    old = load_v2(V2_FILE)
    net = PWSN(old)
    net.backbone = NoContext()
    net.to(device)
    bank = torch.cat([windows(old.encode(*inputs(v))) for v in load_data(DEV).values()]).to(device)
    params = list(net.predictor.parameters())
    opt = torch.optim.AdamW(params, lr=.0018, weight_decay=.002, foreach=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 500, eta_min=.00008)
    scale = torch.tensor([1.,2.5,4.],device=device)
    anchor = None
    for step in range(500):
        if step == 350:
            anchor = Anchor(net,bank[torch.randint(len(bank),(4,16),device=device)])
        batch = bank[torch.randint(len(bank),(48,),device=device)]
        past = batch[:,:CONTEXT]
        y = batch[:,[CONTEXT-1+h for h in STEPS]]
        pred = net.from_history(past)
        per = scaled_errors((pred-y).flatten(0,1),past.repeat_interleave(3,0)).reshape(48,3,49)
        err = (1+per/scale[None,:,None]).sqrt()-1
        loss = (err[:,:,:48].mean(-1)+.15*err[:,:,48]).mean(0).mean()
        if anchor:
            loss = loss + 20*anchor.loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if (step+1)%100==0:
            print("Local control",step+1,float(loss.detach()),flush=True)
    return net.cpu().eval()


@torch.inference_mode()
def compare(net):
    meta = json.loads((OUT/"evaluation.json").read_text(encoding="utf-8"))
    assert meta["checkpoint"] == sha(WEIGHTS) and meta["v2"] == sha(V2_FILE)
    bank = np.load(OUT/"comparison.npz")
    raw = {}
    for key, info in meta["clips"].items():
        z = torch.from_numpy(bank[key+"_z"])
        hist = z.unfold(0,CONTEXT,1).transpose(1,2)[:-1].contiguous()
        base = net.from_history(hist).numpy()
        model = bank[key+"_pred"]
        old = bank[key+"_v2"]
        raw[key] = {}
        for j,h in enumerate(STEPS):
            truth = z[7+h:].numpy()
            err = np.stack([((p[:len(truth)]-truth)**2).mean(1,dtype=np.float64)
                           for p in (model[:,j],base[:,j],old[:,j],old[:,0])],1)
            np.testing.assert_allclose(err[:,0].mean(),info["horizons"][str(h)]["pwsn"],rtol=1e-5)
            raw[key][h] = err
    def summary(names,h):
        e = np.concatenate([raw[k][h] for k in names])
        m = e.mean(0)
        def win(col):
            return sum(int(raw[k][h][:,0].mean()<raw[k][h][:,col].mean()) for k in names)
        return dict(pwsn=m[0],local_only=m[1],recursive=m[2],held=m[3],
                    gain_local=100*(1-m[0]/m[1]),gain_held=100*(1-m[0]/m[3]),
                    wins_local=win(1),wins_held=win(3),
                    pwsn_median=np.median(e[:,0]),v2_median=np.median(e[:,2]),
                    pwsn_max=e[:,0].max(),v2_max=e[:,2].max(),
                    worst_percent_v2_fraction=np.sort(e[:,2])[-max(1,len(e)//100):].sum()/e[:,2].sum())
    return {group:{h:summary(names,h) for h in STEPS} for group,names in meta["sets"].items()}


def main():
    t=time.perf_counter()
    torch.set_num_threads(2)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=fit(device)
    path=OUT/"local_head.pt"
    torch.save(net.predictor.state_dict(),path)
    results=compare(net)
    save_json("control.json",dict(device=device,seed=42,steps=500,sha256=sha(path),checkpoint=sha(WEIGHTS),
                                  seconds=time.perf_counter()-t,totals=results))
    for h,r in results["all"].items():
        print(h,r["gain_local"],r["gain_held"],r["wins_local"],r["worst_percent_v2_fraction"])


if __name__=="__main__":
    main()
