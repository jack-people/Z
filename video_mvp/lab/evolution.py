"""Validation-guided network search. Only locally defined operators can enter the graph."""
import json
import random

import torch
from torch import nn
from torch.fx import symbolic_trace

from pwsn.model import DIM, WIDTH

OPS = ("add", "diff", "gate", "product")
CHANNELS = 32
MIN_DEPTH, MAX_DEPTH = 2, 5


def validate(nodes):
    """Inputs 0..3 are motion, trend, state and content. Every new layer feeds the next."""
    if type(nodes) is not list or not MIN_DEPTH <= len(nodes) <= MAX_DEPTH:
        raise ValueError("Need 2 to 5 layers")
    for i,row in enumerate(nodes):
        if type(row) is not list or len(row)!=3 or row[0] not in OPS:
            raise ValueError("Unsupported operator")
        left,right = row[1:]
        if (type(left) is not int or type(right) is not int or left==right
                or min(left,right)<0 or max(left,right)>=4+i
                or (i and left!=3+i)):
            raise ValueError("Invalid layer connection")
    return nodes


def proposal(path, number):
    if path is None or not path.exists():
        return None,"absent"
    try:
        if path.stat().st_size>2048:
            raise ValueError("Oversize proposal")
        data = json.loads(path.read_bytes())
        if (type(data) is not dict or set(data)!={"round","nodes"}
                or type(data["round"]) is not int):
            raise ValueError("Invalid proposal")
        if data["round"]!=number:
            return None,"different round"
        return validate(data["nodes"]),"received"
    except (OSError,ValueError,RecursionError):
        return None,"invalid"


def evolve(old, prev, number, attempt=0):
    """Never look at audit results. Mutate a parent or explore a fresh connected graph."""
    rng = random.Random(5003*number+attempt)
    val = prev.get("validation",{})
    weaknesses = prev.get("weak",0)
    if val:
        score = val["candidate" if prev["accepted"] else "incumbent"]["mse"]
        # Prefer motion cues for short-term errors, trend for long-term errors.
        weaknesses = max(range(3), key=lambda h:score[h]/max(1e-12,min(
            val[name]["mse"][h] for name in ("copy","mean8","v2_held"))))
    cue = [0,2,1][weaknesses]
    last = prev.get("search",{}).get("candidate")
    for _ in range(100):
        if old and attempt==0 and prev.get("misses",0)%4!=3:
            nodes = [row.copy() for row in old]
            i = rng.randrange(len(nodes))
            if len(nodes)<MAX_DEPTH and rng.random()<.3:
                nodes.append([rng.choice(OPS),len(nodes)+3,cue])
            elif len(nodes)>MIN_DEPTH and rng.random()<.2:
                nodes.pop()
            else:
                left = nodes[i][1]
                right = rng.choice([j for j in range(4+i) if j!=left])
                nodes[i] = [rng.choice(OPS),left,right]
        else:
            nodes = [[rng.choice(OPS),cue,rng.choice([j for j in range(4) if j!=cue])]]
            depth = MIN_DEPTH if attempt else rng.randint(MIN_DEPTH,MAX_DEPTH)
            while len(nodes)<depth:
                i = len(nodes)
                nodes.append([rng.choice(OPS),i+3,rng.randrange(i+3)])
        if nodes!=old and nodes!=last:
            return validate(nodes)
    raise RuntimeError("No new topology found")


class ResidualHead(nn.Module):
    """A causal residual on the shared head. The graph is static after construction."""
    def __init__(self,nodes):
        super().__init__()
        self.nodes = validate(nodes)
        self.inputs = nn.ModuleList(nn.Linear(d,CHANNELS) for d in (DIM,DIM,WIDTH,DIM))
        self.layers = nn.ModuleList(nn.Linear(CHANNELS,CHANNELS) for _ in nodes)
        self.output = nn.Linear(CHANNELS,2*DIM)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,history,latent):
        now = history[:,-1:]
        motion = now-history[:,-2:-1]
        trend = now-history.mean(1,keepdim=True)
        features = [motion*10,trend*5,latent,now]
        states = [layer(t).tanh().expand(-1,3,-1) for layer,t in zip(self.inputs,features)]
        for (op,a,b),layer in zip(self.nodes,self.layers):
            x,y = states[a],states[b]
            if op=="gate":
                joined = x*y.sigmoid()
            elif op=="product":
                joined = x*y
            elif op=="diff":
                joined = x-y
            else:
                joined = x+y
            states.append(layer(joined).tanh())
        direct, smooth = self.output(states[-1]).tanh().chunk(2,-1)
        return .008*direct-.5*smooth*trend


def compile_head(nodes):
    # FX generates the Python forward method used for training. No downloaded code runs.
    return symbolic_trace(ResidualHead(nodes))


def source(net):
    """Export the actual compiled forward and enough information to recreate its modules."""
    nodes = getattr(net,"nodes",None)
    if not nodes:
        cls = "Stream" if hasattr(net,"blend") else "PWSN"
        return f"from lab.model import {cls}\n\n\ndef build():\n    return {cls}()\n"
    return ('"""Generated PWSN head. Run from video_mvp with the recorded main commit."""\n'
            'import torch\nfrom lab.model import Stream\n\n'
            f'NODES = {nodes!r}\n\n\ndef build():\n    return Stream(NODES)\n\n'
            '# This is the forward function of build().evolved.\n'+net.evolved.code.strip()+"\n")


def smoke_check(net):
    """Reject broken candidates before spending a full training budget."""
    head = net.evolved
    device = next(head.parameters()).device
    x = torch.ones(2,8,DIM,device=device)
    h = torch.ones(2,3,WIDTH,device=device)
    y = head(x,h)
    if y.shape!=(2,3,DIM) or not torch.isfinite(y).all():
        raise FloatingPointError("Invalid network output")
    y.sum().backward()
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise FloatingPointError("Invalid network gradient")
    head.zero_grad(set_to_none=True)
