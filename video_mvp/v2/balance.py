"""Measure V2's input sensitivity on the same four clips and ticks as the V1 diagnostic."""
import json

import numpy as np
import torch
from .data import DEV, OUT, load_data
from .predict import inputs, load_model


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model = load_model(OUT/"video_v2.pt")

    def drift(r,a):
        z=model.encode(r,a)
        return (z[8:]-z[7:-1]).square().mean().item()

    rows = {}
    refs = [0,150,299]
    for k,clip in load_data(DEV,center=300).items():
        if not clip["pcm"].shape[1]:
            continue
        r,a=inputs(clip)
        row = dict(native=drift(r,a),
                   fixed_rgb=float(np.mean([drift(r[i:i+1].expand_as(r),a) for i in refs])),
                   fixed_audio=float(np.mean([drift(r,a[i:i+1].expand_as(a)) for i in refs])))
        row["ratio"] = row["fixed_rgb"]/row["fixed_audio"]
        rows[k] = row
    result = {k:float(np.mean([v[k] for v in rows.values()]))
              for k in ("fixed_rgb","fixed_audio","native")}
    result["ratio"] = result["fixed_rgb"]/result["fixed_audio"]
    out = dict(means=result,clips=rows,references=refs)
    (OUT/"balance.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    main()
