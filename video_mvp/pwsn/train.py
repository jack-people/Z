"""Train only on the six original V2 development videos. Each clip stays separate."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from v2.data import DEV, OUT as V2, BASE, load_data, sources
from v2.predict import inputs, load_model as load_v2
from v2.train import scaled_errors
from .model import PWSN, CONTEXT, STEPS

OUT = BASE/"runs"/"pwsn"
V2_FILE = V2/"video_v2.pt"
WEIGHTS = OUT/"pwsn4.pt"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_json(name,d):
    (OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def windows(z):
    """Origin is the last observed tick. Targets are exactly t+1, t+8 and t+30."""
    n = len(z)-CONTEXT-max(STEPS)+1
    if n<=0:
        raise ValueError("Clip too short")
    return z.unfold(0,CONTEXT+max(STEPS),1).transpose(1,2)


def future_windows(batch):
    return torch.stack([batch[:,h:h+CONTEXT] for h in STEPS],1)


def variety(h):
    units = F.normalize(h-h.mean(-1,keepdim=True),dim=-1)
    gram = units@units.transpose(1,2)
    return (gram.square().sum((-1,-2))-4).mean()/12


class Anchor:
    """One MAS consolidation at the warm-up/refinement boundary."""
    def __init__(self,model,examples):
        params=[p for p in model.parameters() if p.requires_grad]
        omega=[torch.zeros_like(p) for p in params]
        for batch in examples:
            pred,*_,z = model.predict_code(batch[:,:CONTEXT])
            # Random unit probes approximate absolute output sensitivity for both modules.
            probe = (torch.randn_like(z)*z).mean() + (torch.randn_like(pred)*pred).mean()
            for w,g in zip(omega,torch.autograd.grad(probe,params)):
                w.add_(g.detach().abs())
        self.weights=torch.cat([w.flatten() for w in omega])
        self.weights=(self.weights/(self.weights.mean()+1e-12)).clamp(max=10)
        self.params=params
        self.reference=torch.nn.utils.parameters_to_vector(params).detach().clone()

    def loss(self):
        delta=torch.nn.utils.parameters_to_vector(self.params)-self.reference
        return (self.weights*delta.square()).mean()


def train(steps=500,seed=42,device="cuda",out=OUT):
    train_clips(load_data(DEV),sources(DEV),V2_FILE,out,steps,seed,device)


def train_clips(clips,manifest,v2_file,out,steps=500,seed=42,device="cpu"):
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    t0=time.perf_counter()
    v2=load_v2(v2_file)
    m=PWSN(v2).to(device)
    target=copy.deepcopy(m.backbone).requires_grad_(False).eval()
    samples=[windows(v2.encode(*inputs(clip))) for clip in clips.values()]
    bank=torch.cat(samples).to(device)
    trainable=[p for p in m.parameters() if p.requires_grad]
    optim=torch.optim.AdamW([{"params":m.backbone.parameters(),"lr":.00045},
                             {"params":m.predictor.parameters(),"lr":.0018}],
                            weight_decay=.002,foreach=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.00008)
    stage=int(steps*.70)
    log=[]
    anchor=None
    metrics={"seed":seed,"steps":steps,"stage_change":stage,"batch":48,"device":str(device),
             "v2_sha256":sha(v2_file),"horizons":STEPS,"trainable":sum(p.numel() for p in trainable),
             "windows":len(bank),"train_files":{k:v["sha256"] for k,v in manifest.items()}}
    loss_scale=torch.tensor([1.,2.5,4.],device=device)
    for step in range(steps):
        if step==stage and steps>=10:
            anchor=Anchor(m,bank[torch.randint(len(bank),(4,16),device=device)])
        batch=bank[torch.randint(len(bank),(48,),device=device)]
        history=batch[:,:CONTEXT]
        future=future_windows(batch)
        y=future[:,:,-1]
        pred,latent,h,w,r,_,world=m.predict_code(history)
        per=scaled_errors((pred-y).flatten(0,1), history.repeat_interleave(3,0)).reshape(48,3,49)
        robust=(1+per/loss_scale[None,:,None]).sqrt()-1
        losses=robust[:,:,:48].mean(-1)+.15*robust[:,:,48]
        forecast=losses.mean(0)
        div=variety(h)
        # Frozen V2 provides the comparable 512-D target. An EMA teacher separately
        # supervises predicted world states without entering the inference path.
        with torch.no_grad():
            tf=future.flatten(0,1)
            zt=target(tf,m.times.expand(tf.shape[0],-1))[0].view(48,3,-1)
        jepa=(1-F.cosine_similarity(latent,zt,dim=-1)).mean()
        mas=anchor.loss() if anchor else forecast.new_zeros(())
        loss=forecast.mean()+.012*jepa+.004*div+20*mas
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        optim.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(target.parameters()),list(m.backbone.parameters()),.01)
        if step==0 or (step+1)%50==0 or step+1==steps:
            record=dict(step=step+1,seconds=round(time.perf_counter()-t0,2),loss=float(loss.detach()),
                        horizons=forecast.detach().tolist(),jepa=float(jepa.detach()),mas=float(mas.detach()),
                        diversity=float(div.detach()),weights=w.detach().mean(0).tolist())
            log.append(record)
            print(record,flush=True)
            (out/"progress.json").write_text(json.dumps(log,indent=2))
    metrics["log"]=log
    metrics["seconds"]=round(time.perf_counter()-t0,2)
    if device=="cuda":
        metrics["gpu"]=torch.cuda.get_device_name()
        metrics["torch_peak_MiB"]=torch.cuda.max_memory_allocated()/2**20
    path=out/WEIGHTS.name
    torch.save(dict(version="PWSN-4",state=m.cpu().eval().state_dict(),metadata=metrics),path)
    metrics["sha256"]=sha(path)
    (out/"training.json").write_text(json.dumps(metrics,indent=2))
    print("Saved",path,metrics["seconds"],"s")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    train(args.steps,device="cpu" if args.cpu or not torch.cuda.is_available() else "cuda",out=args.out)
