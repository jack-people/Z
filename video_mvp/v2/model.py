"""Fixed-length audiovisual codes and a learned causal residual predictor."""
import math

import torch
from torch import nn

CONTEXT = 8
DIM = 512
VISION = 480
N_BANDS = 48
PATCHES = 48
H, W = 24, 32
M = 400


def mel_filters():
    # 12 kHz mono, 512-point FFT, unit-area triangles from DC to Nyquist.
    freqs = torch.linspace(0, 6000, 257)[:, None]
    edges = 700 * (torch.linspace(0, math.log1p(6000/700), N_BANDS+2).exp()-1)
    lo, mid, hi = edges[:-2], edges[1:-1], edges[2:]
    weights = torch.minimum((freqs-lo)/(mid-lo), (hi-freqs)/(hi-mid)).clamp(min=0)
    return weights / weights.sum(0)


def principal_directions(rows, n):
    # Unwhitened linear autoencoder: optimal orthonormal directions for squared
    # reconstruction error. Fit in double precision using training clips only.
    x = rows.double()
    spectrum, basis = torch.linalg.eigh(x.T @ x / len(x))
    basis = basis[:, -n:].flip(1)
    pivot = basis.gather(0, basis.abs().argmax(0, keepdim=True))
    return (basis * pivot.sign()).float(), (spectrum[-n:].sum()/spectrum.sum()).item()


class SliceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("filters", mel_filters())
        self.register_buffer("window", torch.hann_window(M))
        self.register_buffer("rgb_mean", torch.zeros(48))
        self.register_buffer("rgb_basis", torch.zeros(48,10))
        self.register_buffer("mel_basis", torch.zeros(48,32))

    def blocks(self, rgb):
        x = rgb.reshape(-1,6,4,8,4,3).permute(0,1,3,2,4,5)
        return x.reshape(-1,PATCHES,48).float()/255.

    def bands(self, pcm):
        # No data from adjacent ticks. Silence and missing tracks map to zero.
        samples = pcm.reshape(-1,M).float()/32768.
        power = (torch.fft.rfft(samples*self.window, n=512).abs()/100.).square()
        db = (power @ self.filters).clamp_min(1e-8).log10()*10
        return ((db+80.)/80.).clamp(0,1)

    @torch.no_grad()
    def fit(self, train):
        rgb = torch.cat([self.blocks(r).flatten(0,1) for r,p in train.values()])
        mel = torch.cat([self.bands(p) for r,p in train.values()])
        if not torch.any(mel):
            raise ValueError("Include a training video with a non-silent audio track")
        self.rgb_mean.copy_(rgb.mean(0))
        a, held_rgb = principal_directions(rgb-self.rgb_mean, 10)
        # No intercept for sound: the zero vector must stay exactly silent.
        b, held_audio = principal_directions(mel, 32)
        self.rgb_basis.copy_(a)
        self.mel_basis.copy_(b)
        return {"rgb_variance_retained":held_rgb,"mel_energy_retained":held_audio,
                "training_patches":len(rgb),"training_slices":len(mel)}

    def forward(self, rgb, pcm):
        # Fixed scale conversion preserves per-element RMS across compression.
        a = (self.blocks(rgb)-self.rgb_mean) @ self.rgb_basis * math.sqrt(10/48)
        b = self.bands(pcm) @ self.mel_basis * math.sqrt(32/48)
        return torch.cat([a.flatten(1), b], dim=1)

    def decode(self, z):
        a = z[:, :VISION].reshape(-1, PATCHES, 10) / math.sqrt(10/48)
        blocks = a @ self.rgb_basis.T + self.rgb_mean
        rgb = blocks.reshape(-1,6,8,4,4,3).permute(0,1,3,2,4,5).reshape(-1,H,W,3)
        mel = z[:, VISION:] @ self.mel_basis.T / math.sqrt(32/48)
        return rgb, mel


class TemporalFilter(nn.Module):
    """A shared MLP maps the last seven changes to local autoregressive weights."""
    def __init__(self):
        super().__init__()
        i,j = torch.triu_indices(7,7)
        self.register_buffer("upper", i*7+j)
        self.net = nn.Sequential(nn.Linear(59,64), nn.SiLU(), nn.Linear(64,32),
                                 nn.SiLU(), nn.Linear(32,7))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def stats(self, cov):
        energy = cov.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True)
        tri = cov.flatten(-2).index_select(-1,self.upper)
        return torch.cat((tri/(energy+1e-9), torch.log1p(energy*1e6)/10), -1)

    def features(self, x):
        # Vectors in each spatial block share the same temporal weights.
        d = x[:, 1:]-x[:, :-1]
        a = d[:, :, :VISION].reshape(-1,7,PATCHES,10).transpose(1,2)
        b = d[:, :, VISION:].unsqueeze(1)
        aa, bb = a @ a.transpose(-1,-2)/10, b @ b.transpose(-1,-2)/32
        local = self.stats(torch.cat((aa,bb),dim=1))
        context = self.stats(aa.mean(1,keepdim=True)).expand(-1,PATCHES,-1)
        context = torch.cat((context,local[:,PATCHES:]),dim=1)
        tag = torch.cat((torch.zeros_like(local[:,:PATCHES,:1]),
                         torch.ones_like(local[:,PATCHES:,:1])),dim=1)
        return torch.cat((local,context,tag),dim=-1)

    def apply_weights(self, x, weights):
        d = x[:,1:] - x[:,:-1]
        a = d[:,:,:VISION].reshape(-1,7,PATCHES,10).transpose(1,2)
        pa = (weights[:,:PATCHES,:,None]*a).sum(2).flatten(1)
        pb = (weights[:,PATCHES,:,None]*d[:,:,VISION:]).sum(1)
        return x[:,-1] + torch.cat((pa,pb), dim=-1)

    def forward(self, x):
        return self.apply_weights(x,self.net(self.features(x)))


class VideoPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SliceEncoder()
        self.temporal = TemporalFilter()

    def encode(self, rgb, pcm):
        return self.encoder(rgb, pcm)

    def decode(self, z):
        return self.encoder.decode(z)

    def forward(self, rgb, pcm):
        return self.temporal(self.encode(rgb,pcm).reshape(-1,CONTEXT,DIM))
