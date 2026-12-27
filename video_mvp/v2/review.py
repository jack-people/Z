"""Build an offline inspection page from PyTorch results and verify the diagnostics."""
import base64
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from .data import OUT, TEST, DEV, load_data, sources
from .evaluate import dump, error, metrics
from .predict import load_model, inputs
from .train import pairs


def b64(x):
    return base64.b64encode(np.ascontiguousarray(x)).decode("ascii")


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    d = json.loads((OUT/"evaluation.json").read_text(encoding="utf8"))
    for ext,field in [("pt","checkpoint"),("ts","torchscript")]:
        assert sha256((OUT/("video_v2."+ext)).read_bytes()).hexdigest()==d[field]
    for root in [DEV, TEST]:
        for key,row in sources(root).items():
            assert sha256((root/(key+".webm")).read_bytes()).hexdigest()==row["sha256"]
    model = load_model(OUT/"video_v2.pt")
    zfile = np.load(OUT/"holdout.npz")
    audit = {}
    table = []
    for label,length in [("center",300),("complete",None)]:
        all_err, all_detail, clips = [], [], {}
        for key, clip in load_data(TEST,center=length).items():
            report = d[label]["clips"][key]
            r,a = inputs(clip)
            z = model.encode(r,a)
            x,y = pairs(z)
            pred = torch.cat([model.temporal(part) for part in x.split(128)])
            errs = np.stack([error(v,y) for v in [pred,x[:,-1],x.mean(1)]],1)
            for j,k in enumerate(("model","copy","mean8")):
                np.testing.assert_allclose(errs[:,j].mean(),report["full"][k],rtol=1e-5)
            # Extra diagnostic, separate from the model's own decoding benchmark.
            base = r[7:-1].float()/255.
            target = r[8:].float()/255.
            restored = (base+model.decode(pred)[0]-model.decode(x[:,-1])[0]).clamp(0,1)
            extra = np.stack([error(restored,target),error(base,target),
                              error(r.float().unfold(0,8,1)[:-1].mean(-1)/255.,target)],1)
            clips[key] = metrics(extra)
            all_err.append(errs)
            all_detail.append(extra)
            if label=="center":
                np.testing.assert_allclose(pred.numpy(),zfile[key+"_prediction"],atol=2e-6)
                np.testing.assert_allclose(z.numpy(),zfile[key+"_embedding"],atol=2e-6)
                table.append(dict(name=report["source"]["title"],key=key,source=report["source"]["page"],
                    audio=report["audio_present"],start=report["start"],scores=report["full"],
                    rgb=b64(r.numpy()),pred=b64(pred.numpy()),z=b64(z.numpy()),errors=errs.tolist()))
            if label=="complete" and key=="flirt":
                replay=np.load(OUT/"prediction/next.npy")
                np.testing.assert_allclose(replay,pred[180-8].numpy(),atol=2e-6)
        totals = metrics(np.concatenate(all_err))
        assert totals["tick_wins"] == d[label]["totals"]["full"]["tick_wins"]
        audit[label] = {"totals":metrics(np.concatenate(all_detail)),"clips":clips}
        print(label,"held-out metrics verified",totals,"detail preview vs raw baselines",audit[label]["totals"])
    dump(OUT/"detail_preview.json",audit)
    packet = dict(items=table, weights=model.encoder.rgb_basis.tolist(),offset=model.encoder.rgb_mean.tolist(),
                  totals=d["center"]["totals"]["full"],sha=d["checkpoint"])
    template=Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    (OUT/"模型演示.html").write_text(template.replace("__PACKET__", json.dumps(packet,ensure_ascii=False,
            allow_nan=False,separators=(",",":"))),encoding="utf-8")


if __name__=="__main__":
    main()
