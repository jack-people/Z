"""Video Embedding V1 and a small masked self-attention next-vector predictor."""
import math

import numpy as np
import torch
from torch import nn

PAD, PATCH, BYTE_DIM, DIM = 256, 512, 32, 512
MAX_PATCHES = 32


def patch_batch(payloads: list[bytes]) -> torch.Tensor:
    if not payloads or not all(payloads):
        raise ValueError("Expected nonempty slice payloads")
    n = (max(map(len, payloads)) + PATCH - 1) // PATCH
    if n > MAX_PATCHES:
        raise ValueError("Slice exceeds the embedding patch limit")
    data = torch.full((len(payloads), n * PATCH), PAD, dtype=torch.long)
    for i, raw in enumerate(payloads):
        # Cast to long before padding. A uint8 buffer cannot represent 256.
        data[i, :len(raw)] = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
    return data.view(len(payloads), n, PATCH)


class VideoEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.byte = nn.Embedding(257, BYTE_DIM, padding_idx=PAD)
        # Smooth, ordered initialization for RGB values; the PAD row stays zero.
        with torch.no_grad():
            angle = torch.arange(256)[:, None] * torch.arange(1, 17)[None, :] * math.pi / 255
            self.byte.weight[:256].copy_(torch.cat((angle.sin(), angle.cos()), dim=-1))
        self.project = nn.Linear(PATCH * BYTE_DIM, DIM)
        self.cls = nn.Parameter(torch.randn(1, 1, DIM) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, MAX_PATCHES + 1, DIM) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(DIM, 8, 2048, dropout=0, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(DIM)

    def forward(self, ids):
        b, n, _ = ids.shape
        mask = ids.eq(PAD).all(dim=-1)
        mask = torch.cat((mask.new_zeros(b, 1), mask), dim=1)
        x = self.project(self.byte(ids).flatten(2))
        x = torch.cat((self.cls.expand(b, -1, -1), x), dim=1) + self.pos[:, :n+1]
        for layer in self.blocks:
            x = layer(x, src_key_padding_mask=mask)
        return self.norm(x[:, 0])


class Predictor(nn.Module):
    """A single decoder-only block. Zero residual starts exactly at persistence."""
    def __init__(self, context: int):
        super().__init__()
        self.context = context
        self.pos = nn.Parameter(torch.randn(1, context, DIM) * 0.02)
        self.block = nn.TransformerEncoderLayer(DIM, 8, 1024, dropout=0, activation="gelu",
                                                batch_first=True, norm_first=True)
        self.out = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)
        mask = torch.ones(context, context, dtype=torch.bool).triu(1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        t = x.size(1)
        if t < 1 or t > self.context:
            raise ValueError("Invalid context length")
        h = self.block(x + self.pos[:, :t], src_mask=self.causal_mask[:t, :t])
        return x + self.out(h)


@torch.no_grad()
def embed(encoder, slices, device):
    encoder.eval()
    batches = []
    for i in range(0, len(slices), 16):
        ids = patch_batch([s.payload for s in slices[i:i+16]])
        batches.append(encoder(ids.to(device)))
    z = torch.cat(batches)
    if not torch.isfinite(z).all():
        raise FloatingPointError("Non-finite embedding")
    return z


def pairs(z, context):
    if len(z) <= context:
        raise ValueError(f"Need at least {context + 1} slices for training or evaluation")
    # Consecutive histories end immediately before their target. No cross-clip pairs.
    return z[:-1].unfold(0, context, 1).transpose(1, 2), z[context:]
