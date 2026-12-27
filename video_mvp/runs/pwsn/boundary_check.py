"""Offline oracle diagnostic for the PWSN-4 release. No training or network.
Run from any directory with the project's Python. Uses saved evaluation vectors.
For each window / output block / horizon, allow independent weights that can see
the true future. Neither the target nor the optimizers are used in real inference.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
STEPS = (1, 8, 30)
LIMIT = np.array([.25,.8,1.0])
COLS = ["pwsn","copy","hold","free_oracle","bounded_lower","bounded_upper"]


def oracle(d, y):
    # d: (batch of spatial or audio blocks, 7, channels)
    # y: (same batch, channels, 3), target minus V2 one-step base
    # Free coefficients: projection onto the span of the seven differences.
    _, sigma, vt = np.linalg.svd(d, full_matrices=False)
    projection = vt @ y
    projection *= (sigma > 1e-14 * sigma[:,:1])[:,:,None]
    free = np.square(y-vt.swapaxes(-1,-2)@projection).sum(1)
    # Bounded correction: min ||y - d.T @ w||^2 where |w| <= LIMIT.
    # Dual: any r gives a lower bound 2<r,y> - ||r||^2 - 2*LIMIT*||d@r||_1.
    # Feasible w gives an upper bound. Retain the best valid bounds.
    dt = d.swapaxes(-1,-2)
    gram = d @ dt
    b = d @ y
    inv = 1 / np.maximum(gram.trace(axis1=1,axis2=2),1e-30)[:,None,None]
    w = np.zeros_like(b)
    p = w
    upper = (y*y).sum(1)
    lower = np.zeros_like(upper)
    for k in range(1,97):
        new = np.clip(p+(b-gram@p)*inv,-LIMIT,LIMIT)
        p = new + (k-1)/(k+2)*(new-w)
        w = new
        if k in (8,24,48,72,96):
            r = y - dt@w
            cost = (r*r).sum(1)
            dual = 2*(r*y).sum(1) - cost - 2*LIMIT*np.abs(d@r).sum(1)
            upper = np.minimum(upper,cost)
            lower = np.maximum(lower,dual)
    assert np.all(lower<=upper+1e-10)
    assert np.all(free<=upper+1e-9)
    return free,lower,upper


def analyze(z,pred,v2):
    t = np.arange(7,len(z)-1)
    valid = (t[:,None]+STEPS)<len(z)
    future = z[np.minimum(t[:,None]+STEPS,len(z)-1)].astype(float)
    base = v2[:,0].astype(float)
    delta = np.diff(z,axis=0)[t[:,None]+np.arange(-7,0)].astype(float)
    ref = z[t].astype(float)
    total = np.zeros((len(t),3,len(COLS)))
    slices = {}
    for label,sl,nb,c in [('vision',slice(0,480),48,10), ('audio',slice(480,None),1,32)]:
        d = delta[:,:,sl].reshape(len(t),7,nb,c).transpose(0,2,1,3).reshape(-1,7,c)
        y = (future-base[:,None,:])[:,:,sl].reshape(len(t),3,nb,c).transpose(0,2,3,1).reshape(-1,c,3)
        free,lower,upper = oracle(d,y)
        part = np.stack([np.square((future-a)[:,:,sl]).sum(2) for a in (pred,ref[:,None,:],base[:,None,:])]
                         + [x.reshape(len(t),nb,3).sum(1) for x in (free,lower,upper)],axis=2)
        assert np.all(part[:,:,4][valid]<=part[:,:,0][valid]+1e-5)
        total += part
        slices[label] = np.where(valid[:,:,None],part,0.).sum(0)/valid.sum(0)[:,None]/(nb*c)
    slices["all"] = np.where(valid[:,:,None],total,0.).sum(0)/valid.sum(0)[:,None]/512
    return slices


def main():
    meta = json.loads((ROOT/"evaluation.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((ROOT/"pwsn4.pt").read_bytes()).hexdigest()==meta["checkpoint"]
    with np.load(ROOT/"comparison.npz") as bank:
        by_clip = {}
        for name,clip in meta["clips"].items():
            by_clip[name]=analyze(*(bank[name+"_"+s] for s in ["z","pred","v2"]))
            for j,h in enumerate(STEPS):
                row = clip["horizons"][str(h)]
                np.testing.assert_allclose(by_clip[name]['all'][j,:3],
                                           [row[k] for k in ['pwsn','copy','v2_once']],rtol=1e-5,atol=1e-12)
            print("verified",name,flush=True)
    def format_rows(names):
        return {group:{h:dict(zip(COLS,val)) for h,val in
                       zip(STEPS,np.mean([by_clip[k][group] for k in names],0))}
                for group in ("all","vision","audio")}
    results = {key:format_rows(names) for key,names in meta['sets'].items()}
    for h,s in results['all']['all'].items():
        print(h,s)
        print("fraction of current MSE",np.array([s[k] for k in COLS[3:]])/s['pwsn'])
    (ROOT/'boundary.json').write_text(json.dumps(dict(checkpoint=meta['checkpoint'],
        columns=COLS,limits=LIMIT.tolist(),totals=results,
        clips={key:format_rows([key]) for key in by_clip}),indent=2,allow_nan=False),encoding='utf-8')


if __name__=="__main__":
    main()
