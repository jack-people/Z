"""CPU entry point. Three direct future vectors plus an optional diagnostic projection."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch

from v2.data import arrays
from v2.predict import inputs
from video import STEP, read_video
from .model import PWSN, STEPS, CONTEXT
from .train import WEIGHTS, OUT, sha


def load(path=WEIGHTS):
    bundle=torch.load(path,map_location="cpu",weights_only=True)
    if bundle["version"]!="PWSN-4" or tuple(bundle["metadata"]["horizons"])!=STEPS:
        raise ValueError("Expected PWSN-4 with 1/8/30 tick horizons")
    model=PWSN()
    model.load_state_dict(bundle["state"],strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def export(m,path):
    r=torch.randint(0,256,(1,8,24,32,3),dtype=torch.uint8)
    p=torch.randint(-9000,9001,(1,8,400),dtype=torch.int16)
    x=m.encode(r,p).reshape(1,8,512)
    module=torch.jit.trace_module(m,{"forward":(r,p),"from_history":(x,),
                                  "encode":(r[0],p[0]),"decode":(x[0],)})
    module.save(str(path))
    check=torch.jit.load(str(path),map_location="cpu").eval()
    rgb,pcm=r.repeat(3,1,1,1,1),p.repeat(3,1,1)
    torch.testing.assert_close(m(rgb,pcm),check(rgb,pcm),rtol=1e-4,atol=2e-6)
    print("Exported",path)


@torch.no_grad()
def run(m,path,video,limit,out,compare=False):
    samples=read_video(video,limit=limit)
    if len(samples)<CONTEXT:
        raise ValueError("At least 8 observed slices are required")
    history=samples[-CONTEXT:]
    r,p=inputs(arrays(history))
    x=m.encode(r,p)
    pred,_,_,gates,regions,links,world=m.predict_code(x[None])
    pred=pred[0]
    assert pred.shape==(3,512) and torch.isfinite(pred).all()
    image,audio=m.decode(pred)
    base=m.decode(x[-1:])[0]
    detail=(image+r[-1:].float()/255.-base).clamp(0,1)
    out.mkdir(exist_ok=True,parents=True)
    np.save(out/"forecast.npy",pred.numpy())
    np.savez(out/"state.npz",history=x.numpy(),world=world.numpy()[0],
             rgb=image.clamp(0,1).numpy(),mel=audio.clamp(0,1).numpy(),
             detail_preview=detail.numpy(),fusion=gates[0].numpy(),
             regions=regions[0].numpy(),interaction=links[0].numpy())
    info=dict(checkpoint=sha(path),video=str(video),shape=list(pred.shape),
              observed=len(samples),last_tick=len(samples)-1,horizons=list(STEPS),
              target_ticks=[len(samples)-1+h for h in STEPS],
              target_seconds=[float(history[-1].start+h*STEP) for h in STEPS],
              fusion=gates[0].tolist(),regions=regions[0].tolist())
    (out/"forecast.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Prediction times (s):",info["target_seconds"],"shape:",info["shape"])
    print("Saved:",out/"forecast.npy")
    if compare:
        from .control import load_local
        from .evaluate import roll
        from .train import V2_FILE, load_v2
        local = load_local().from_history(x[None])[0]
        v2 = roll(load_v2(V2_FILE),x[None])[0]
        np.savez(out/"comparison.npz", pwsn=pred.numpy(), local=local.numpy(), v2=v2.numpy(),
                 held=v2[:1].expand_as(v2).numpy(), copy=x[-1:].expand_as(v2).numpy(),
                 mean8=x.mean(0).expand_as(v2).numpy())
        print("Comparisons:",out/"comparison.npz")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=WEIGHTS)
    parser.add_argument("--limit",type=int,default=300)
    parser.add_argument("--out",type=Path,default=OUT/"latest")
    parser.add_argument("--video",type=Path)
    parser.add_argument("--export",action="store_true")
    parser.add_argument("--compare",action="store_true",help="Also run local and frozen V2 controls")
    args=parser.parse_args()
    if args.video and not CONTEXT <= args.limit <= 1800:
        parser.error("--limit needs to be 8..1800")
    torch.set_num_threads(2)
    net=load(args.model)
    if args.export:
        export(net,args.model.with_suffix(".ts"))
    if args.video:
        run(net,args.model,args.video,args.limit,args.out,args.compare)
    elif not args.export:
        parser.error("Supply --video or --export")
