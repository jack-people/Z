"""Independently recompute errors, then build a self-contained offline comparison."""
import base64
import csv
import json
from pathlib import Path

import numpy as np
import torch
from .predict import load
from .train import OUT,WEIGHTS, V2_FILE,sha
from .model import STEPS
from v2.data import TEST,DEV,sources,load_data
from .fetch import FRESH
from .data_checks import verify

def b64(x):
    return base64.b64encode(np.ascontiguousarray(x,dtype="<f4")).decode("ascii")


def main():
    torch.set_num_threads(2)
    metrics=json.loads((OUT/"evaluation.json").read_text(encoding="utf8"))
    assert metrics["checkpoint"]==sha(WEIGHTS)
    assert metrics["ts"]==sha(WEIGHTS.with_suffix(".ts"))
    assert metrics["v2"]==sha(V2_FILE)
    for root in [DEV,TEST,FRESH]:
        for k,v in sources(root).items():
            verify(root,k,v)
    m=load()
    bank=np.load(OUT/"comparison.npz")
    packet={"items":[], "totals":metrics["totals"],"offset":m.encoder.rgb_mean.tolist(),
            "basis":m.encoder.rgb_basis.tolist(), "hash":metrics["checkpoint"][:16]}
    if (OUT/"control.json").exists():
        from .control import load_local
        ctrl = json.loads((OUT/"control.json").read_text(encoding="utf-8"))
        assert ctrl["checkpoint"] == sha(WEIGHTS) and ctrl["sha256"] == sha(OUT/"local_head.pt")
        packet["control"] = ctrl["totals"]["all"]
        local = load_local()
    with (OUT/"errors.csv").open(encoding="utf-8") as f:
        records=list(csv.DictReader(f))
    assert len(records)==(292+285+263)*10
    combined={h:[] for h in STEPS}
    for name,clip in metrics["clips"].items():
        z,p,v,f,r=(bank[name+"_"+key] for key in ("z","pred","v2","fusion","regions"))
        assert z.shape==(300,512) and p.shape==v.shape==(292,3,512)
        assert np.isfinite(z).all() and np.isfinite(p).all() and np.isfinite(v).all()
        np.testing.assert_allclose(f.sum(1),1,atol=1e-6)
        np.testing.assert_allclose(r.sum(1),1,atol=1e-6)
        item=dict(name=clip["source"]["title"],source=clip["source"]["page"],key=name,
                  start=clip["start"],audio=clip["audio"],fresh=name in metrics["sets"]["fresh"],
                  scores=clip["horizons"],z=b64(z),pred=b64(p),v2=b64(v),fusion=f.tolist(),
                  region=r.tolist(),errors=[])
        for j,h in enumerate(STEPS):
            n=293-h
            target=z[7+h:]
            arr=np.stack([np.mean((cand-target)**2,axis=1) for cand in
                         (p[:n,j],v[:n,j],z[7:7+n],np.stack([z[i:i+8].mean(0) for i in range(n)]))],1)
            rows=[row for row in records if row["clip"]==name and int(row["step"])==h]
            assert len(rows)==n and all(int(row["target"])-int(row["origin"])==h for row in rows)
            assert all(abs(float(row["target_s"])-float(row["observed_s"])-h/30)<1e-6 for row in rows)
            for i,col in enumerate(("pwsn","v2","copy","mean8")):
                np.testing.assert_allclose(arr[:,i],[float(row[col]) for row in rows],atol=1e-9,rtol=1e-5)
                np.testing.assert_allclose(arr[:,i].mean(dtype=np.float64),
                                clip["horizons"][str(h)][col],atol=1e-10,rtol=1e-5)
            item["errors"].append(arr[:,:2].tolist())
            combined[h].append(arr)
        packet["items"].append(item)
    for h in STEPS:
        vals=np.concatenate(combined[h])
        print(h,vals.shape,vals.mean(0,dtype=np.float64))
        for i,k in enumerate(("pwsn","v2","copy","mean8")):
            np.testing.assert_allclose(vals[:,i].mean(dtype=np.float64),
                              metrics["totals"]["all"][str(h)]["full"][k],rtol=1e-5)
    # Check standalone video input against the matching benchmark prefix.
    idx=180-8-(len(load_data(TEST)["flirt"]["rgb"])-300)//2
    demo=np.load(OUT/"example/forecast.npy")
    np.testing.assert_allclose(demo,bank["flirt_pred"][idx],atol=3e-6,rtol=1e-4)
    if "control" in packet:
        sample = np.load(OUT/"example/comparison.npz")
        x = torch.from_numpy(np.load(OUT/"example/state.npz")["history"]).unsqueeze(0)
        np.testing.assert_allclose(sample["pwsn"],demo)
        np.testing.assert_allclose(sample["v2"],bank["flirt_v2"][idx],atol=1e-5,rtol=1e-4)
        np.testing.assert_allclose(sample["local"],local.from_history(x)[0].numpy(),atol=1e-6)
    html=Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    (OUT/"PWSN对比演示.html").write_text(html.replace("__PACKET__",
        json.dumps(packet,ensure_ascii=False,separators=(",",":"),allow_nan=False)),encoding="utf-8")
    print("Verified predictions, source index, timings, scores and interactive payload.")


if __name__=="__main__":
    main()
