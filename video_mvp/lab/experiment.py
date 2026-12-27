"""One bounded experiment. Re-evaluate the incumbent before accepting a change."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from pwsn.model import CONTEXT, DIM, PWSN, STEPS, VISION
from pwsn.train import sha
from v2.train import scaled_errors
from .data import BASE, LAB, TICKS, shard
from .model import Stream
from .evolution import evolve, proposal, smoke_check, source
from .sources import SPLITS, HASHES

START = CONTEXT-1
COUNT = TICKS-START-max(STEPS)
PROTOCOL = "public16-300-v1"
CALIBRATION_START = 210


def chunks(rows, size, device, count=COUNT):
    for left in range(0,count,size):
        right = min(left+size,count)
        block = np.stack([r[left:right+START+max(STEPS)] for r in rows])
        pack = torch.from_numpy(block).to(device)
        observed = pack[:,:START+right-left]
        target = torch.stack([pack[:,START+h:START+h+right-left,:DIM] for h in STEPS],2)
        yield observed, target


def history(observed):
    return observed[:,:,:DIM].unfold(1,CONTEXT,1).transpose(-1,-2).flatten(0,1)


def recipe(round_id, misses, weak):
    # On a plateau vary temporal credit assignment, objective and step size.
    # Every fourth failure retries from the original PWSN-4 initialization.
    k = misses % 4
    emphasis = [1.,1.,1.]
    if round_id>1:
        emphasis[weak] = [1.35,1.7,2.,1.25][k]
    # Additional retries gradually reduce step sizes, without repeating the same four trials.
    decay = 1 / (1 + .25*(misses//4))
    return dict(seed=70+round_id, chunk=[16,24,12,32][k], epochs=[3,3,4,4][k],
                lr=[.00035,.00018,.00009,.00055][k]*decay, emphasis=emphasis,
                mse_weight=[.2,.4,.65,.1][k], restart=bool(misses and k==3))


def candidate(base, incumbent, cfg, restart, nodes=None):
    torch.manual_seed(cfg["seed"])
    model = Stream(nodes)
    if restart or not isinstance(incumbent,Stream):
        diff = model.load_state_dict(base.state_dict(),strict=False)
        if diff.unexpected_keys or any(not k.startswith(("context.","detail.","direct.","spatial.","step_scale","blend","evolved."))
                                       for k in diff.missing_keys):
            raise ValueError(diff)
    else:
        # Only transfer graph-specific projections whose input meanings are unchanged.
        state = incumbent.state_dict()
        if nodes!=incumbent.nodes:
            state = {k:v for k,v in state.items()
                     if not k.startswith("evolved.") or (nodes and k.startswith("evolved.inputs."))}
        diff = model.load_state_dict(state,strict=False)
        if diff.unexpected_keys or any(not k.startswith("evolved.") for k in diff.missing_keys):
            raise ValueError(diff)
    return model


def fit(model, rows, cfg, device):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=cfg["lr"],weight_decay=.002)
    scale = torch.tensor([1.,2.5,4.],device=device)
    weights = torch.tensor(cfg["emphasis"],device=device)
    for epoch in range(cfg["epochs"]):
        state = None
        train_count = CALIBRATION_START-START-max(STEPS)
        for observed, target in chunks(rows,cfg["chunk"],device,train_count):
            pred, state = model(observed,state)
            state = state.detach()  # truncate gradients, keep each stream's values
            err = (pred-target).reshape(-1,3,DIM)
            per = scaled_errors(err.flatten(0,1),history(observed).repeat_interleave(3,0))
            robust = (1+per.view(-1,3,49)/scale[None,:,None]).sqrt()-1
            loss = robust[:,:,:48].mean(-1)+.15*robust[:,:,48]
            loss = loss+cfg["mse_weight"]*err.square().mean(-1)*100/scale
            opt.zero_grad(set_to_none=True)
            (loss*weights).mean().backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
        print(f"epoch {epoch+1}, last loss {loss.detach().mean().item():.6f}",flush=True)
    return model.eval()


def choose_blend(gram):
    """Convex four-way grid. Always retain at least a quarter of the stream."""
    grid = torch.tensor([[20-i-j-k,i,j,k] for i in range(16) for j in range(16-i)
                         for k in range(16-i-j)],dtype=gram.dtype,device=gram.device)/20
    costs = ((grid@gram)*grid).sum(-1)
    return grid[costs.argmin(1)]


@torch.no_grad()
def calibrate(net, rows, device):
    # The final 90 ticks of each TRAINING source do not enter the stream
    # optimizer. Warm the recurrent state on the prefix and use 60 origins
    # wholly inside the tail for the tiny horizon-specific regression.
    gram = torch.zeros(len(STEPS),4,4,dtype=torch.float64,device=device)
    state = None
    tick = START
    for x,y in chunks(rows,24,device):
        raw,state = net(x,state,ablate="blend")
        skip = max(0,CALIBRATION_START-tick)
        tick += raw.shape[1]
        if skip>=raw.shape[1]:
            continue
        xs = history(x[:,skip:])
        preds = net.components(raw[:,skip:].flatten(0,1),xs)
        errors = (preds-y[:,skip:].flatten(0,1).unsqueeze(2)).double()
        gram += (errors@errors.transpose(-1,-2)).sum(0)
    net.blend.copy_(choose_blend(gram))
    return net.blend.tolist()


@torch.no_grad()
def measure(base, incumbent, challenger, rows, device, diagnostics=False):
    errors = {}
    carries = {}
    for observed, y in chunks(rows,24,device):
        x = history(observed)
        preds = dict(copy=x[:,-1,None],mean8=x.mean(1,keepdim=True),
                     v2_held=base.prior(x)[:,None],pwsn4=base.from_history(x))
        for name, model in (("incumbent",incumbent),("candidate",challenger)):
            if isinstance(model,Stream):
                pred, carries[name] = model(observed,carries.get(name))
                preds[name] = pred.flatten(0,1)
            else:
                preds[name] = preds["pwsn4"]
        if diagnostics:
            for part in ("memory","detail","spatial","direct","blend","evolved"):
                name = "without_"+part
                pred, carries[name] = challenger(observed,carries.get(name),ablate=part)
                preds[name] = pred.flatten(0,1)
        for name, pred in preds.items():
            e = (pred-y.flatten(0,1)).square().reshape(len(rows),-1,3,DIM)
            scores = torch.stack([q.mean(-1,dtype=torch.float64) for q in
                                  (e,e[...,:VISION],e[...,VISION:])],-1)
            errors.setdefault(name,[]).append(scores.cpu())
    results = {}
    for name, parts in errors.items():
        clips = torch.cat(parts,1).mean(1)
        if not torch.isfinite(clips).all():
            raise ValueError(f"Nonfinite results in {name}")
        results[name] = dict(zip(("mse","vision","audio"),clips.mean(0).T.tolist()))
        results[name]["per_clip"] = clips[:,:,0].tolist()
    return results


def decide(val):
    incumbent = np.asarray(val["incumbent"]["mse"])
    proposal = np.asarray(val["candidate"]["mse"])
    if not np.isfinite([incumbent, proposal]).all() or (incumbent<=0).any() or (proposal<0).any():
        raise ValueError("Invalid MSE")
    gain = 100*(1-proposal/incumbent)
    return bool(gain.mean()>=.20 and gain.min()>=-.50), gain.tolist()


def save_report(path, report):
    path.mkdir(parents=True,exist_ok=True)
    (path/"latest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    verdict = "采用候选模型" if report["accepted"] else "保留上一版"
    lines = ["# PWSN 云端实验", "", f"第 {report['round']} 轮 · {verdict} · 当前最佳 {report['best']}",
             "", f"[云端运行记录]({report['run_url']}) · [当前最佳权重](best.pt) · [详细指标](latest.json)",
             "", "[候选架构源码](candidate.py) · [保留架构源码](champion.py) · [实验规则](https://github.com/jack-people/Z/blob/main/video_mvp/lab/README.md)",
             "", f"架构来源 {report['search']['origin']} · 新增预测头层数 {len(report['search']['candidate'])} · 重试 {len(report['search']['failures'])} 次",
             "", "每段取前 300 片。验证集决定是否晋级，复核集只报告结果。误差越小越好。"]
    for split,title in (("validation","验证集"),("audit","复核集")):
        lines.extend(["",f"## {title}","", " | 模型 | 33 毫秒 | 267 毫秒 | 1 秒 |".strip(),
                      "|---|---:|---:|---:|"])
        for name,s in report[split].items():
            lines.append("| "+name+" | "+" | ".join(f"{v:.8f}" for v in s["mse"])+" |")
    (path/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def trial(base,incumbent,rows,validation,device,prev,n,cfg,proposal_path):
    parent = getattr(incumbent,"nodes",None)
    proposed,status = proposal(proposal_path,n)
    if proposed and proposed==parent:
        proposed,status = None,"unchanged"
    failures = []
    for attempt in range(2):
        external = proposed is not None and attempt==0
        nodes = proposed if external else evolve(parent,prev,n,attempt)
        recipe_used = cfg.copy()
        if attempt:
            recipe_used.update(lr=cfg["lr"]/2,chunk=8)
        print("Probing architecture", nodes, flush=True)
        try:
            model = candidate(base,incumbent,recipe_used,recipe_used["restart"],nodes).to(device)
            smoke_check(model)
            fit(model,rows,recipe_used,device)
            recipe_used["blend_stream_v2_copy_mean"] = calibrate(model,rows,device)
            val = measure(base,incumbent,model,validation,device,diagnostics=True)
            decide(val)
        except (RuntimeError,FloatingPointError,ValueError) as exc:
            if attempt:
                raise
            print("Retrying with a smaller graph and a lower learning rate:",exc,flush=True)
            failures.append(dict(error=type(exc).__name__,nodes=nodes))
            continue
        search = dict(origin="pwsn-proposals" if external else "automatic",proposal=status,
                      parent=parent,candidate=nodes,failures=failures)
        return model,recipe_used,search,val


def run(out, device, cache, proposal_path=None):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(device=="cpu")
    reference = BASE/"pwsn4.pt"
    base = PWSN()
    base.load_state_dict(torch.load(reference,map_location="cpu",weights_only=True)["state"])
    base.to(device).eval()
    last = out/"latest.json"
    best_file = out/"best.pt"
    if last.exists() != best_file.exists():
        raise ValueError("Incomplete state, refusing to reset the experiment")
    prev = json.loads(last.read_text()) if last.exists() else {}
    incumbent = base
    if prev:
        if (prev["protocol"]!=PROTOCOL or sha(best_file)!=prev["best_sha256"]
                or prev["sources"]!=HASHES or prev["reference_sha256"]!=sha(reference)):
            raise ValueError("Experiment or checkpoint changed")
        ckpt = torch.load(best_file,map_location="cpu",weights_only=True)
        if ckpt["kind"]=="stream":
            incumbent = Stream(ckpt.get("nodes"))
        else:
            incumbent = PWSN()
        if isinstance(incumbent,Stream):
            ckpt["state"].setdefault("blend",incumbent.blend.clone())
        incumbent.load_state_dict(ckpt["state"])
        incumbent.to(device).eval()
        for key, value in base.encoder.state_dict().items():
            if not torch.allclose(incumbent.encoder.state_dict()[key],value,rtol=1e-5,atol=1e-6):
                raise ValueError("Incompatible encoder, start a separate experiment")
    n = prev.get("round",0)+1
    misses = prev.get("misses",0)
    cfg = recipe(n,misses,prev.get("weak",0))
    print("Round",n,cfg,flush=True)
    def data(split):
        return [shard(split,name,base,cache) for name in SPLITS[split]]
    rows = data("train")
    validation = data("validation")
    challenger,cfg,search,val = trial(base,incumbent,rows,validation,device,prev,n,cfg,proposal_path)
    cfg["calibration_start"] = CALIBRATION_START
    accepted, gain = decide(val)
    best = challenger if accepted else incumbent
    best_name = f"stream-r{n}" if accepted else prev.get("best","PWSN-4")
    print("Validation gain (%)",gain,"retaining",best_name,flush=True)
    audit = measure(base,incumbent,challenger,data("audit"),device)
    out.mkdir(parents=True,exist_ok=True)
    if accepted or not prev:
        torch.save(dict(kind="stream" if isinstance(best,Stream) else "pwsn4",nodes=getattr(best,"nodes",None),
                        state=best.cpu().state_dict()),best_file)
    for filename,net in (("candidate.py",challenger),("champion.py",best)):
        (out/filename).write_text(source(net),encoding="utf8",newline="\n")
    search.update(champion=getattr(best,"nodes",None),
                  candidate_sha256=sha(out/"candidate.py"),champion_sha256=sha(out/"champion.py"))
    url = "https://github.com/jack-people/Z/actions/runs/"+os.environ.get("GITHUB_RUN_ID","")
    report = dict(protocol=PROTOCOL,round=n,commit=os.environ.get("GITHUB_SHA","local"),
                  run_url=url,recipe=cfg,accepted=accepted,gain=gain,best=best_name,search=search,
                  best_sha256=sha(best_file),reference_sha256=sha(reference),
                  misses=0 if accepted else misses+1,weak=int(np.argmin(gain)),
                  sources=HASHES,splits={k:list(v) for k,v in SPLITS.items()},
                  origins_per_video=COUNT,validation=val,audit=audit)
    save_report(out,report)
    print((out/"README.md").read_text(encoding="utf8"),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=LAB/"results")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--proposal",type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        run(args.out,args.device,root,args.proposal)
