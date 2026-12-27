"""Score the fixed released model on sources that were unavailable to fitting."""
import csv
from hashlib import sha256
import json

import numpy as np
import torch

from .data import OUT, TEST, load_data, sources
from .model import CONTEXT, VISION
from .train import pairs
from .predict import inputs, load_model

KEYS = ["model","copy","mean8"]


def error(a,b):
    return (a-b).flatten(1).square().mean(1).numpy().astype(np.float64)


def metrics(e):
    p,c,m = e.mean(axis=0).tolist()
    return dict(n=len(e),model=p,copy=c,mean8=m,
                gain_copy_pct=100*(1-p/c) if c > 1e-15 else None,
                gain_mean_pct=100*(1-p/m) if m > 1e-15 else None,
                beats_both=bool(p<c and p<m),
                tick_wins=int(((e[:,0]<e[:,1]) & (e[:,0]<e[:,2])).sum()))


def dump(path, payload):
    path.write_text(json.dumps(payload,indent=2,allow_nan=False,ensure_ascii=False),encoding="utf-8")


@torch.no_grad()
def assess(m, ts, data, name):
    r,a = inputs(data)
    z = m.encode(r,a)
    x,y = pairs(z)
    pred = torch.cat([m.temporal(b) for b in x.split(128)])
    # Equivalence of exported inference using 8 raw frames vs. pre-encoded windows.
    ids = torch.arange(len(y))[:,None] + torch.arange(CONTEXT)
    output = torch.cat([ts(r[i],a[i]) for i in ids.split(32)])
    torch.testing.assert_close(output,pred,rtol=1e-4,atol=2e-6)
    decoded,mel = m.decode(y)
    actual = r[CONTEXT:].float()/255.
    audio = m.encoder.bands(a[CONTEXT:])
    variants = [pred,x[:,-1],x.mean(1)]
    recon = [m.decode(v) for v in variants]
    if not all(torch.isfinite(v).all() for v in variants):
        raise RuntimeError(name)
    report = {}
    for group,s in (("full",slice(None)),("visual",slice(None,VISION)),("audio",slice(VISION,None))):
        report[group] = np.stack([error(v[:,s],y[:,s]) for v in variants],axis=1)
    report["rgb"] = np.stack([error(image.clamp(0,1),actual) for image,_ in recon],axis=1)
    report["mel"] = np.stack([error(band.clamp(0,1),audio) for _,band in recon],axis=1)
    report["raw_rgb"] = np.stack([report["rgb"][:,0],
            error(r[CONTEXT-1:-1].float()/255.,actual),
            error(r[ids].float().mean(1)/255.,actual)],axis=1)
    report["raw_mel"] = np.stack([report["mel"][:,0],
            error(m.encoder.bands(a)[CONTEXT-1:-1],audio),
            error(m.encoder.bands(a)[ids].mean(1),audio)],axis=1)
    extra = dict(rgb_reconstruction_mse=float(error(decoded.clamp(0,1),actual).mean()),
                 mel_reconstruction_mse=float(error(mel.clamp(0,1),audio).mean()),
                 variance=float(y.var(0,unbiased=False).mean()),
                 rgb_repeats=int((report["raw_rgb"][:,1]==0).sum()),
                 ts_max_difference=float((pred-output).abs().max()))
    if data["pcm"].shape[1]:
        extra["audio_to_visual_shift_ratio"] = float(
            (32*report["audio"][:,1].mean())/(480*report["visual"][:,1].mean()+1e-16))
    return report,extra,z.numpy(),pred.numpy()


def summarize(reports, data, top):
    result = {}
    for kind in next(iter(reports.values())):
        names = [k for k in reports if not (kind in ["audio","mel","raw_mel"] and
                                             not data[k]["pcm"].shape[1])]
        e = np.concatenate([reports[k][kind] for k in names])
        result[kind] = metrics(e)
        if kind in ["full","visual"]:
            high = np.concatenate([reports[k][kind][top[k]] for k in names])
            changed = np.concatenate([reports[k][kind][reports[k]["raw_rgb"][:,1]>0] for k in names])
            result[kind+"_moving"] = metrics(changed)
            result[kind+"_top25"] = metrics(high)
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    path = OUT/"video_v2.pt"
    info = json.loads((OUT/"training.json").read_text())
    assert sha256(path.read_bytes()).hexdigest() == info["checkpoint_sha256"]
    manifest = sources(TEST)
    assert not set(manifest).intersection(info["files"])
    assert set(info["source_sha256"].values()).isdisjoint(v["sha256"] for v in manifest.values())
    assert len({v["sha256"] for v in manifest.values()}) == len(manifest) == 6
    m = load_model(path)
    ts = torch.jit.load(str(path.with_suffix(".ts")),map_location="cpu").eval()
    scores = dict(checkpoint=info["checkpoint_sha256"],
                  torchscript=sha256(path.with_suffix(".ts").read_bytes()).hexdigest())
    rows, vectors = [], {}
    for label, center in [("center",300),("complete",None)]:
        data = load_data(TEST, center=center)
        reports, top, clips = {}, {}, {}
        for name,clip in data.items():
            rep,extra,z,p = assess(m,ts,clip,name)
            reports[name] = rep
            if center:
                vectors[name+"_embedding"], vectors[name+"_prediction"] = z,p
            top[name] = np.argsort(-rep["raw_rgb"][:,1],kind="stable")[:len(p)//4]
            flag = np.zeros(len(p),dtype=int)
            flag[top[name]] = 1
            clips[name] = dict(source=manifest[name], start=float(clip["time"][0]),
                      audio_present=bool(clip["pcm"].shape[1]), diagnostics=extra,
                      **{k:metrics(val) for k,val in rep.items()})
            for i in range(len(p)):
                row = dict(group=label,clip=name,target_index=CONTEXT+i,
                           time=float(clip["time"][CONTEXT+i]),top25=flag[i])
                for kind,arr in rep.items():
                    for key,v in zip(KEYS,arr[i]):
                        row[kind+"_"+key] = float(v)
                rows.append(row)
            print(label,name, "gains vs copy/mean, all then visual",
                  [round(clips[name][k][key],2) for k in ("full","visual")
                   for key in ("gain_copy_pct","gain_mean_pct")])
        totals = summarize(reports,data,top)
        scores[label] = dict(clips=clips,totals=totals)
        print(label,"total")
        for k,s in totals.items():
            print(k,s["n"],"MSE",["%.8g"%s[key] for key in KEYS],"gains",
                  round(s["gain_copy_pct"],3),round(s["gain_mean_pct"],3))
    np.savez_compressed(OUT/"holdout.npz",**vectors)
    dump(OUT/"evaluation.json",scores)
    with (OUT/"errors.csv").open("w",newline="",encoding="utf-8") as fh:
        writer = csv.DictWriter(fh,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
