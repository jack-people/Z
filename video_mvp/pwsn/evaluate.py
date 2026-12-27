"""Same history and same target coordinates for every method. No teacher forcing."""
import csv
import json
from time import perf_counter
import numpy as np
import torch
from torch.nn.functional import normalize

from v2.data import TEST, OUT as V2, load_data, sources
from v2.predict import inputs, load_model as load_v2
from .fetch import FRESH
from .data_checks import verify
from .model import CONTEXT, STEPS, VISION
from .train import OUT, WEIGHTS, V2_FILE, sha, save_json
from .predict import load


def roll(net,x):
    """Free run the unmodified V2 predictor. All appended vectors are predictions."""
    result=[]
    for step in range(1,max(STEPS)+1):
        p=net.temporal(x)
        if step in STEPS:
            result.append(p)
        x=torch.cat((x[:,1:],p[:,None]),dim=1)
    return torch.stack(result,1)


def scores(arr):
    mean = arr.mean(0,dtype=np.float64)
    result = {name:float(v) for name,v in zip(METHODS,mean)}
    result.update(n=len(arr),wins=int((arr[:,0]<arr[:,1]).sum()),
                  gain_v2=100*(1-mean[0]/max(mean[1],1e-15)),
                  gain_copy=100*(1-mean[0]/max(mean[2],1e-15)),
                  gain_mean8=100*(1-mean[0]/max(mean[3],1e-15)),
                  gain_zero_context=100*(1-mean[0]/max(mean[5],1e-15)))
    return result


METHODS = ("pwsn","v2","copy","mean8","v2_once","zero_context",
           "no_unit_1","no_unit_2","no_unit_3","no_unit_4")


def compare(predictions,target,dim=slice(None)):
    return np.stack([((a[:,dim]-target[:,dim])**2).mean(1).cpu().numpy()
                     for a in predictions],axis=1)


def describe(m,old,clip,ts):
    r,a=inputs(clip)
    z=m.encode(r,a)
    torch.testing.assert_close(z,old.encode(r,a),rtol=0,atol=0)
    x=z.unfold(0,CONTEXT,1).transpose(1,2)[:-1].contiguous()
    # All 292 prefixes are forecast. Labels outside the file are never scored.
    out,latent,h,w,regions,links,world=m.predict_code(x)
    if not torch.isfinite(out).all():
        raise RuntimeError("Non-finite predictions")
    idx=torch.arange(len(x))[:,None]+torch.arange(CONTEXT)
    if ts is not None:
        scripted=torch.cat([ts(r[j],a[j]) for j in idx.split(48)])
        torch.testing.assert_close(scripted,out,atol=3e-6,rtol=1e-4)
    v2=roll(old,x)
    if not torch.isfinite(v2).all():
        raise RuntimeError("Non-finite V2 rollout")
    drop=[m.predict_code(x,ablate=i)[0] for i in (-2,0,1,2,3)]
    u=normalize(h,dim=-1)
    similarity=u@u.transpose(1,2)
    diagnostics=dict(fusion=w.mean(0).tolist(),fusion_sd=w.std(0).tolist(),
                     regions=regions.mean(0).tolist(),exchange=links.mean(0).tolist(),
                     unit_cosine=similarity.mean(0).tolist(),
                     ts_max_diff=float((scripted-out).abs().max()) if ts is not None else None)
    errors={}
    for j,step in enumerate(STEPS):
        count=len(z)-CONTEXT-step+1
        target=z[CONTEXT-1+step:]
        options=[out[:,j],v2[:,j],x[:,-1],x.mean(1),v2[:,0]]+[p[:,j] for p in drop]
        options=[p[:count] for p in options]
        errors[step]={"full":compare(options,target),
                      "visual":compare(options,target,slice(0,VISION)),
                      "audio":compare(options,target,slice(VISION,None))}
        movement=(r[CONTEXT-1+step:].float()-r[CONTEXT-1:CONTEXT-1+count].float()).square().mean((1,2,3))
        errors[step]["movement"]=movement.numpy()
    vectors=dict(z=z.numpy(),pred=out.numpy(),v2=v2.numpy(),fusion=w.numpy(),regions=regions.numpy())
    return errors,diagnostics,vectors


def reduce_metrics(reports,keys,step):
    raw=[reports[k][step] for k in keys]
    all_err=np.concatenate([e["full"] for e in raw])
    moving=np.concatenate([e["full"][e["movement"]>0] for e in raw])
    common=np.concatenate([e["full"][:300-CONTEXT-max(STEPS)+1] for e in raw])
    high=np.concatenate([e["full"][np.argsort(-e["movement"],kind="stable")[:len(e["full"])//4]]
                         for e in raw])
    visual=np.concatenate([e["visual"] for e in raw])
    audio=np.concatenate([e["audio"] for e in raw if np.any(e["audio"]>0)])
    return {name:scores(values) for name,values in
            [("full",all_err),("common",common),("moving",moving),("high",high),
             ("visual",visual),("audio",audio)]}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    start=perf_counter()
    meta=json.loads((OUT/"training.json").read_text())
    assert meta["sha256"]==sha(WEIGHTS) and meta["v2_sha256"]==sha(V2_FILE)
    m=load()
    old=load_v2(V2_FILE)
    ts=torch.jit.load(str(WEIGHTS.with_suffix(".ts")),map_location="cpu").eval()
    for k,v in old.state_dict().items():
        mk=k.replace("temporal.","prior.")
        assert torch.equal(v,m.state_dict()[mk])
    known=json.loads((V2/"evaluation.json").read_text(encoding="utf-8"))
    manifest={}
    clips={}
    sets={}
    for label,root in [("v2_test",TEST),("fresh",FRESH)]:
        names=sources(root)
        sets[label]=list(names)
        manifest.update(names)
        for k,src in names.items():
            verify(root,k,src)
        clips.update(load_data(root,center=300))
    digests=set(row["sha256"] for row in manifest.values())
    assert len(digests)==len(clips)==10 and digests.isdisjoint(meta["train_files"].values())
    sets["all"]=list(clips)
    per_clip,totals,arrays,records,raw={},{},{},[],{}
    for name,clip in clips.items():
        errors,diagnostics,save=describe(m,old,clip,ts)
        raw[name]=errors
        for k,v in save.items():
            arrays[name+"_"+k]=v
        per_clip[name]=dict(source=manifest[name], diagnostics=diagnostics,
                            audio=bool(clip["pcm"].shape[-1]),start=float(clip["time"][0]),
                            horizons={s:scores(e["full"]) for s,e in errors.items()})
        if name in sets["v2_test"]:
            np.testing.assert_allclose(per_clip[name]["horizons"][1]["v2"],
                known["center"]["clips"][name]["full"]["model"],rtol=2e-4,atol=1e-10)
        print(name, [round(per_clip[name]["horizons"][s]["gain_v2"],3) for s in STEPS],flush=True)
        for step,e in errors.items():
            for i,vals in enumerate(e["full"]):
                t=i+CONTEXT-1
                rec=dict(clip=name,step=step,origin=t,target=t+step,
                         observed_s=float(clip["time"][t]),target_s=float(clip["time"][t+step]),
                         motion=float(e["movement"][i]))
                rec.update({key:float(v) for key,v in zip(METHODS,vals)})
                rec.update(visual_pwsn=float(e["visual"][i,0]),visual_v2=float(e["visual"][i,1]),
                           audio_pwsn=float(e["audio"][i,0]),audio_v2=float(e["audio"][i,1]))
                records.append(rec)
    for label,keys in sets.items():
        totals[label]={s:reduce_metrics(raw,keys,s) for s in STEPS}
        for s in STEPS:
            score=totals[label][s]["full"]
            print(label,s, {k:float("%.7g"%score[k]) for k in ("pwsn","v2","copy","mean8","gain_v2","gain_zero_context")})
    with (OUT/"errors.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    np.savez_compressed(OUT/"comparison.npz",**arrays)
    save_json("evaluation.json",dict(checkpoint=sha(WEIGHTS),ts=sha(WEIGHTS.with_suffix(".ts")),
               v2=sha(V2_FILE),sets=sets,clips=per_clip,totals=totals,elapsed=perf_counter()-start))
    print("Evaluation seconds:",perf_counter()-start)


if __name__=="__main__":
    main()
