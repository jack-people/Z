"""Causal streaming extension of PWSN-4. A row in a batch owns one video."""
import torch
from torch import nn
from torch.nn import functional as F
from pwsn.model import PWSN, WIDTH, UNITS, R, STEPS, CONTEXT, HZ
from v2.model import DIM, VISION
from .data import DETAIL
from .evolution import compile_head

SLOTS = 16


class Stream(PWSN):
    def __init__(self,nodes=None):
        super().__init__()
        self.nodes = nodes
        self.evolved = compile_head(nodes) if nodes is not None else None
        self.detail = nn.Sequential(nn.Linear(DETAIL*2,32), nn.SiLU(), nn.Linear(32,R))
        self.context = nn.Linear(WIDTH,16)
        # Shared head, per-cell local and pooled high-resolution features.
        self.spatial = nn.Sequential(nn.Linear(R+16+20,48), nn.SiLU(), nn.Linear(48,14))
        self.direct = nn.Linear(WIDTH,DIM)
        for layer in (self.direct, self.spatial[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("step_scale",torch.tensor([.35,.8,1.]).reshape(1,3,1))
        self.register_buffer("blend",torch.tensor([[1.,0.,0.,0.]]*len(STEPS)))

    def components(self, pred, x):
        # Same causal inputs for the stream and three fixed alternatives.
        others = torch.stack((self.prior(x),x[:,-1],x.mean(1)),1)
        return torch.cat((pred.unsqueeze(2),others[:,None].expand(-1,len(STEPS),-1,-1)),2)

    def recurrent(self, histories, extra, carry, reset=False):
        # Input B x T x 8 x D. Overlap is used for local statistics only.
        b, t = histories.shape[:2]
        core = self.backbone
        x = histories.flatten(0,1)
        groups, events, regions = core.regions(x,self.times.expand(b*t,-1))
        g = core.project(groups.view(1,b,t,-1).expand(UNITS,-1,-1,-1))
        event = events[:,-1] + extra.mean(1)
        v, logits = core.event(event.view(1,b,t,-1).expand(UNITS,-1,-1,-1)).chunk(2,-1)
        memory = [] if carry is None else list(carry.unbind(3))
        state = x.new_zeros(UNITS,b,3,WIDTH) if not memory else memory[-1]
        readouts = []
        for i in range(t):
            if reset:
                memory = []
                state = torch.zeros_like(state)
            gate = (logits[:,:,i:i+1]+core.decay_gate+core.time_gate).sigmoid()
            update = (v[:,:,i:i+1]+g[:,:,i:i+1]+core.feedback*state+
                      core.exchange*state.mean(2,keepdim=True)).tanh()
            state = F.layer_norm((1-gate)*state+gate*update,(WIDTH,))
            if memory:
                past = torch.stack(memory,3)
                n = len(memory)
                ages = torch.arange(n,0,-1,dtype=x.dtype,device=x.device)
                clock = torch.stack((ages/HZ,torch.log1p(ages),torch.cos(ages)), -1)
                score = core.age(clock[None,None].expand(UNITS,1,-1,-1)).squeeze(-1)
                kv = core.memory(past.flatten(2,3)).view(UNITS,b,3,n,65)
                query = core.query(state).unsqueeze(3)
                a = ((query*kv[...,:64]).sum(-1)/8+kv[...,64]+score.unsqueeze(2)).softmax(-1)
                read = (a.unsqueeze(-1)*past).sum(3)
                readouts.append(F.layer_norm(state+read,(WIDTH,)))
            else:
                readouts.append(state)
            memory = (memory+[state])[-SLOTS:]
        merged = torch.stack(readouts,2).flatten(1,2)
        world, scales = core.mix(merged,regions)[:2]
        return world, scales, torch.stack(memory,3)

    @staticmethod
    def neighbors(now):
        grid = now.view(-1,6,8,10).permute(0,3,1,2)
        pad = F.pad(grid,(1,1,1,1),mode="replicate")
        adjacent = torch.stack([pad[:,:,y:y+6,x:x+8] for y,x in
                                ((0,1),(2,1),(1,0),(1,2))],2)
        return adjacent.permute(0,3,4,2,1).reshape(-1,48,4,10)-now[:,:,None]

    def corrections(self, x, detail, latent, ablate):
        now = x[:,-1,:VISION].reshape(-1,48,10)
        change = now-x[:,-2,:VISION].reshape(-1,48,10)
        obs = torch.cat((detail,now,change*10),-1)
        ctx = self.context(latent)[:,:,None].expand(-1,-1,48,-1)
        head = self.spatial(torch.cat((obs[:,None].expand(-1,3,-1,-1),ctx),-1)).tanh()
        # Neighbor features and direct writes are independent of local motion.
        spatial = (head[...,:4,None]*self.neighbors(now)[:,None]).sum(-2)*.08
        direct = (self.direct(latent).tanh()*.008
                  + F.pad(head[...,4:].flatten(2)*.012,(0,DIM-VISION)))
        spatial = F.pad(spatial.flatten(2),(0,DIM-VISION))
        return self.step_scale*(direct*(ablate!="direct")+spatial*(ablate!="spatial"))

    def forward(self, ticks, carry=None, *, ablate=None):
        """Pass a 7-tick overlap plus NEW observed ticks, never targets."""
        b, length, _ = ticks.shape
        t = length-CONTEXT+1
        if t < 1:
            raise ValueError("Need 8 or more ticks")
        hist = ticks[:,:,:DIM].unfold(1,CONTEXT,1).transpose(-1,-2)
        hi = ticks[:,:,DIM:].reshape(b,length,48,DETAIL)
        detail = torch.cat((hi[:,7:],(hi[:,7:]-hi[:,6:-1])*10),-1)
        extra = self.detail(detail.flatten(0,1))
        if ablate=="detail":
            extra = torch.zeros_like(extra)
        world, scales, state = self.recurrent(hist,extra,carry,reset=ablate=="memory")
        x = hist.flatten(0,1)
        feat = self.prior.features(x)
        corr, latent = self.predictor(world,scales,feat)
        weights = self.prior.net(feat)[:,None]+self.residual_limits*corr.tanh()
        local = self.prior.apply_weights(x.repeat_interleave(3,0),weights.flatten(0,1))
        pred = local.reshape(-1,3,DIM)+self.corrections(x,extra,latent,ablate)
        if self.evolved is not None and ablate!="evolved":
            pred = pred+self.evolved(x,latent)
        if not self.training and ablate!="blend":
            pred = (self.components(pred,x)*self.blend[None,:,:,None]).sum(2)
        return pred.view(b,t,len(STEPS),DIM), state
