"""Fit a spatial/spectral embedding, freeze it, then train a one-step predictor."""
import argparse
import json
import hashlib
import time

import numpy as np
import torch
from .data import DEV, OUT, load_data, sources
from .model import VideoPredictor, CONTEXT, M, VISION

SEED = 42
STEPS = 600


def tensors(arrays, device="cpu"):
    result = {}
    for k, clip in arrays.items():
        x = torch.from_numpy(clip["rgb"].copy()).to(device)
        pcm = clip["pcm"]
        if pcm.shape[-1]==0:
            pcm = np.zeros((len(x), M), dtype=np.int16)
        result[k] = x, torch.from_numpy(pcm.copy()).to(device)
    return result


def pairs(z):
    if len(z) <= CONTEXT:
        raise ValueError("A training clip needs at least nine ticks")
    x = z.unfold(0,CONTEXT,1).transpose(1,2)[:-1]
    return x, z[CONTEXT:]


def scaled_errors(err, hist):
    # Normalize by past motion, with a floor to limit the weight of still regions.
    def group(v):
        a = v[:,:VISION].reshape(-1,48,10).mean(2)
        b = v[:,VISION:].mean(1,keepdim=True)
        return torch.cat((a,b),dim=1)
    energy = group((hist[:,1:]-hist[:,:-1]).square().mean(1))
    delta = group(err.square())
    return (delta/(energy+1e-5)).clamp_min(0)


def fit(data, device, seed=SEED, steps=STEPS):
    torch.manual_seed(seed)
    model = VideoPredictor()
    info = model.encoder.fit(data)
    model.to(device)
    codes = [model.encoder(r.to(device),a.to(device)) for r,a in data.values()]
    # Do not concatenate before windowing: no example can cross a file boundary.
    xs, ys = zip(*(pairs(z) for z in codes))
    x,y = torch.cat(xs),torch.cat(ys)
    net = model.temporal
    features = torch.cat([net.features(chunk) for chunk in x.split(256)])
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    for _ in range(steps):
        idx = torch.randint(len(y), (96,), device=device)
        history = x[idx]
        pred = net.apply_weights(history,net.net(features[idx]))
        residual = scaled_errors(pred-y[idx], history)
        # Pseudo-Huber loss bounds the influence of abrupt cuts.
        costs = torch.sqrt(1+residual)
        loss = costs[:,:48].mean() + .15*costs[:,48].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([net(p) for p in x.split(256)])
        info.update(seed=seed, steps=steps, examples=len(y), files=list(data),
                    mse=float((pred-y).square().mean()),
                    copy=float((x[:,-1]-y).square().mean()),
                    mean8=float((x.mean(1)-y).square().mean()))
    return model, info


def gains(m):
    return [round(100*(1-m[0]/b),2) for b in m[1:]]


@torch.no_grad()
def score(model, pair, device):
    r,a = pair
    z = model.encoder(r.to(device), a.to(device))
    x,y = pairs(z)
    pred = torch.cat([model.temporal(b) for b in x.split(256)])
    return {key:[float((v[:,s]-y[:,s]).square().mean()) for v in (pred,x[:,-1],x.mean(1))]
            for key,s in (("full",slice(None)),("visual",slice(0,480)),("audio",slice(480,None)))}


def development(device, steps):
    clips = tensors(load_data(DEV))
    tests = tensors(load_data(DEV,center=300))
    scores = {}
    for k, held in tests.items():
        model, info = fit({n:c for n,c in clips.items() if n!=k},device,steps=steps)
        results = score(model,held,device)
        scores[k] = dict(training=info, test=results)
        print(k, results, "full",gains(results["full"]),"visual",gains(results["visual"]),flush=True)
    means = {m:np.mean([s["test"][m] for s in scores.values()],0).tolist()
             for m in ("full","visual","audio")}
    for key, val in means.items():
        print(key, val, gains(val))
    (OUT/"development.json").write_text(json.dumps(dict(clips=scores,means=means),indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev",action="store_true")
    p.add_argument("--steps",type=int,default=STEPS)
    p.add_argument("--cpu",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    start = time.perf_counter()
    device = torch.device("cuda" if not args.cpu and torch.cuda.is_available() else "cpu")
    if args.dev:
        development(device,args.steps)
    else:
        model,info = fit(tensors(load_data(DEV)),device,steps=args.steps)
        info["source_sha256"] = {k:v["sha256"] for k,v in sources(DEV).items()}
        info["seconds"] = time.perf_counter()-start
        info["device"] = str(device)
        info["learned_weights"] = sum(p.numel() for p in model.parameters()) + 48*(1+10+32)
        if device.type == "cuda":
            info["gpu"] = torch.cuda.get_device_name()
            info["torch_peak_MiB"] = torch.cuda.max_memory_allocated()/2**20
        path = OUT/"video_v2.pt"
        torch.save(dict(version=2,state=model.cpu().state_dict(),info=info),path)
        info["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (OUT/"training.json").write_text(json.dumps(info,indent=2))
        print(info)
    print("elapsed",time.perf_counter()-start)


if __name__ == "__main__":
    main()
