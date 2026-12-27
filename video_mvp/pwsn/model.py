"""PWSN-4. Batched independent units, one cross-unit exchange and a shared direct head."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from v2.model import SliceEncoder, TemporalFilter, VISION, CONTEXT, DIM

UNITS, WIDTH, R = 4, 256, 64
STEPS = (1, 8, 30)
HZ = 30


class ParallelLinear(nn.Module):
    """Independent weight and bias for each unit, evaluated in one batch."""
    def __init__(self, n_in, n_out):
        super().__init__()
        self.w = nn.Parameter(torch.empty(UNITS, n_in, n_out))
        self.b = nn.Parameter(torch.zeros(UNITS, 1, n_out))
        for w in self.w.unbind(0):
            nn.init.xavier_uniform_(w)

    def forward(self, x):
        # Unit-first: U x B x window x channels.
        out = torch.baddbmm(self.b, x.flatten(1, 2), self.w)
        return out.reshape(UNITS, x.shape[1], x.shape[2], -1)


class TimeRegions(nn.Module):
    """Only past data. Seven transitions partitioned into 2, 3, 2."""
    def __init__(self):
        super().__init__()
        self.change = nn.Linear(DIM,R)
        self.content = nn.Linear(DIM,R)
        self.clock = nn.Linear(3,R)
        self.cross = nn.Sequential(nn.Linear(3*R,3*R),nn.SiLU(),nn.Linear(3*R,3*R))
        self.score = nn.Linear(R,1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def describe(self, delta, dt):
        rate = delta.square().mean(-1,keepdim=True)
        clock = torch.cat([dt,torch.log1p(dt*HZ),torch.log1p(rate*1e5)/8],-1)
        return self.change(delta*torch.rsqrt(rate+1e-6))+self.clock(clock)

    def forward(self, x, times):
        # The middle spans 2->5, with two overlapping two-step comparisons.
        dt = (times[:,1:] - times[:,:-1]).unsqueeze(-1)
        dif = self.describe(x[:,1:]-x[:,:-1],dt)
        mid = self.describe(x[:,4:6]-x[:,2:4], (times[:,4:6]-times[:,2:4]).unsqueeze(-1))
        raw = torch.stack([dif[:,:2].mean(1), mid.mean(1), dif[:,5:].mean(1)],1)
        regions = raw+self.cross(raw.flatten(1)).reshape(-1,3,R)
        weights = self.score(regions).softmax(1)
        whole = (regions*weights).sum(1,keepdim=True)
        groups = torch.cat([whole,regions],1).flatten(1)
        event = dif+self.content(x[:,1:])
        return groups,event,weights.squeeze(-1)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.regions = TimeRegions()
        self.project = ParallelLinear(4*R, WIDTH)
        self.event = ParallelLinear(R, WIDTH*2)
        self.decay_gate = nn.Parameter(torch.tensor([1.4,0.,-1.4]).reshape(1,1,3,1)
                                       .repeat(UNITS,1,1,WIDTH))
        self.feedback = nn.Parameter(torch.empty(UNITS,1,3,WIDTH).uniform_(-.3,.3))
        self.exchange = nn.Parameter(torch.empty(UNITS,1,3,WIDTH).uniform_(-.15,.15))
        self.time_gate = nn.Parameter(torch.zeros(UNITS,1,3,WIDTH))
        self.memory = ParallelLinear(WIDTH,65)
        self.query = ParallelLinear(WIDTH,64)
        self.age = ParallelLinear(3,1)
        self.scales = ParallelLinear(WIDTH,1)
        self.send = ParallelLinear(WIDTH,3*64)
        self.receive = ParallelLinear(64,WIDTH)
        self.gate = nn.Linear(WIDTH,1)
        self.fuse = nn.Sequential(nn.Linear((UNITS+1)*WIDTH,WIDTH), nn.LayerNorm(WIDTH))
        self.register_buffer("self_mask",torch.eye(UNITS,dtype=torch.bool))

    def forward(self,x,times,ablate=-1):
        groups,event,regions = self.regions(x,times)
        c = self.project(groups[None,:,None].expand(UNITS,-1,-1,-1))
        v,g = self.event(event.unsqueeze(0).expand(UNITS,-1,-1,-1)).chunk(2,-1)
        dt = (times[:,1:]-times[:,:-1])*HZ
        state = torch.zeros_like(c).expand(-1,-1,3,-1)
        history = []
        for i in range(CONTEXT-1):
            gate = torch.sigmoid(g[:,:,i:i+1]+self.decay_gate+
                                 self.time_gate*dt[None,:,i,None,None])
            phi = torch.tanh(v[:,:,i:i+1]+c+self.feedback*state+
                             self.exchange*state.mean(2,keepdim=True))
            state = F.layer_norm(state+gate*phi,(WIDTH,))
            history.append(state)
        # Address only preceding states by content, actual age and learned utility.
        past = torch.stack(history[:-1],3)
        age = times[:,-1:]-times[:,1:-1]
        time_feats = torch.stack((age,torch.log1p(age*HZ),torch.cos(age*HZ)),dim=-1)
        age_score = self.age(time_feats[None].expand(UNITS,-1,-1,-1)).squeeze(-1)
        kv = self.memory(past.flatten(2,3)).reshape(UNITS,x.size(0),3,6,65)
        q = self.query(state).unsqueeze(3)
        address = ((q*kv[...,:64]).sum(-1)/8+kv[...,64]+age_score.unsqueeze(2)).softmax(-1)
        read = (address.unsqueeze(-1)*past).sum(3)
        state = F.layer_norm(state+read,(WIDTH,))
        return self.mix(state,regions,ablate)

    def mix(self,state,regions,ablate=-1):
        h = (self.scales(state).softmax(2)*state).sum(2).transpose(0,1)
        # Exactly one exchange. No self message. Ablations also mask outgoing messages.
        query,key,value = self.send(h.transpose(0,1).unsqueeze(2)).squeeze(2).transpose(0,1).chunk(3,-1)
        scores = (query @ key.transpose(1,2))/8
        off = self.self_mask
        if ablate >= 0:
            off = off | self.self_mask[ablate][None,:]
        interaction = scores.masked_fill(off,-1e4).softmax(-1)
        message = (interaction @ value).transpose(0,1).unsqueeze(2)
        mixed = F.layer_norm(h+self.receive(message).squeeze(2).transpose(0,1),(WIDTH,))
        logits = self.gate(mixed).squeeze(-1)
        if ablate >= 0:
            keep = (~self.self_mask[ablate]).to(state.dtype)
            mixed = mixed*keep[None,:,None]
            logits = logits.masked_fill(self.self_mask[ablate],-1e4)
        weights = logits.softmax(1)
        combined = (weights[:,:,None]*mixed).sum(1)
        world = self.fuse(torch.cat((combined,mixed.flatten(1)),dim=1))
        scales = (weights[:,:,None,None]*state.transpose(0,1)).sum(1)
        return world,scales,h,weights,regions,interaction


class SharedPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("conditions",torch.tensor(
            [[float(h)/HZ,math.log1p(h)/math.log(31),*map(float,one)]
             for h,one in zip(STEPS,((1,0,0),(0,1,0),(0,0,1)))]))
        self.horizon = nn.Linear(5,WIDTH)
        self.summary = nn.Linear(3*WIDTH,WIDTH)
        self.temporal = nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))
        self.state = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,24),nn.Tanh())
        self.block = nn.Sequential(nn.Linear(59,64),nn.SiLU())
        self.kernel = nn.Sequential(nn.Linear(64+24+5,64),nn.SiLU(),nn.Linear(64,7))
        nn.init.normal_(self.kernel[-1].weight,std=.002)
        nn.init.zeros_(self.kernel[-1].bias)

    def forward(self,world,scales,features):
        cond = self.conditions
        x = world[:,None] + self.summary(scales.flatten(1))[:,None] + scales + self.horizon(cond)
        future = self.temporal(x)
        info = self.state(future)
        local = self.block(features)
        context = torch.cat((info,cond[None].expand(x.shape[0],-1,-1)),dim=-1)
        inputs = torch.cat((local[:,None].expand(-1,3,-1,-1),
                            context[:,:,None].expand(-1,-1,49,-1)),dim=-1)
        return self.kernel(inputs),future


class PWSN(nn.Module):
    def __init__(self, v2=None):
        super().__init__()
        self.encoder = SliceEncoder()
        self.prior = TemporalFilter()
        if v2 is not None:
            self.encoder.load_state_dict(v2.encoder.state_dict())
            self.prior.load_state_dict(v2.temporal.state_dict())
        self.prior.requires_grad_(False)
        self.backbone = Backbone()
        self.predictor = SharedPredictor()
        self.register_buffer("times", (torch.arange(CONTEXT,dtype=torch.float32)-7)/HZ)
        self.register_buffer("residual_limits",torch.tensor([.25,.8,1.]).view(1,3,1,1))

    def predict_code(self,x,times=None,ablate=-1):
        if times is None:
            times = self.times.expand(x.size(0),-1)
        z,s,h,w,r,links = self.backbone(x,times,ablate)
        feat = self.prior.features(x)
        if ablate == -2:
            z,s = torch.zeros_like(z),torch.zeros_like(s)
        corr,latent = self.predictor(z,s,feat)
        # Start all horizons from the one-step V2 filter, then learn bounded
        # scale-conditioned changes. No predicted vector is fed back here.
        weights = self.prior.net(feat)[:,None]+self.residual_limits*torch.tanh(corr)
        repeated = x[:,None].expand(-1,3,-1,-1).reshape(-1,CONTEXT,DIM)
        pred = self.prior.apply_weights(repeated,weights.flatten(0,1)).reshape(-1,3,DIM)
        return pred,latent,h,w,r,links,z

    def forward(self,rgb,pcm):
        return self.predict_code(self.encoder(rgb,pcm).reshape(-1,CONTEXT,DIM))[0]

    def from_history(self,x):
        return self.predict_code(x)[0]

    def encode(self,rgb,pcm):
        return self.encoder(rgb,pcm)

    def decode(self,z):
        return self.encoder.decode(z)
