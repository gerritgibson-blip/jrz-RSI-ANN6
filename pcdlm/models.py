"""PC-Delta byte LM: gated delta-rule fast-weight memory (predictive-coding memory) + SwiGLU.

Device-agnostic (CPU / CUDA / MPS). The memory recurrence is always computed in float32,
the projections may run under autocast (bf16 on CUDA).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256

PRESETS = {
    'tiny':  dict(d=256, layers=4, heads=4, dk=64),    # ~3.0M params, CPU friendly
    'small': dict(d=512, layers=8, heads=8, dk=64),    # ~23.5M params
    'base':  dict(d=768, layers=12, heads=12, dk=64),  # ~78.6M params, needs a GPU
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d, mult=2):
        super().__init__()
        self.wi = nn.Linear(d, 2 * d * mult, bias=False)
        self.wo = nn.Linear(d * mult, d, bias=False)

    def forward(self, x):
        a, b = self.wi(x).chunk(2, -1)
        return self.wo(F.silu(a) * b)


def detach(tree):
    if isinstance(tree, torch.Tensor):
        return tree.detach()
    return [detach(t) for t in tree]


def cat_states(a, b):
    if isinstance(a, torch.Tensor):
        return torch.cat([a, b])
    return [cat_states(x, y) for x, y in zip(a, b)]


def slice_states(a, n):
    if isinstance(a, torch.Tensor):
        return a[:n]
    return [slice_states(x, n) for x in a]


def gdr_recurrent(q, k, v, g, beta, S):
    """Reference implementation (slow). q,k [B,H,T,dk]; v [B,H,T,dv]; g,beta [B,H,T]; S [B,H,dk,dv]."""
    outs = []
    for t in range(q.shape[2]):
        S = S * g[:, :, t].exp()[..., None, None]
        err = (v[:, :, t] - torch.einsum('bhkv,bhk->bhv', S, k[:, :, t])) * beta[:, :, t, None]
        S = S + torch.einsum('bhk,bhv->bhkv', k[:, :, t], err)
        outs.append(torch.einsum('bhkv,bhk->bhv', S, q[:, :, t]))
    return torch.stack(outs, 2), S


def gdr_chunk(q, k, v, g, beta, S, C=64):
    """Chunk-parallel gated delta rule (WY/UT transform). Exact; matmul-bound."""
    T = q.shape[2]
    dev, dt = q.device, q.dtype
    outs = []
    for s in range(0, T, C):
        qc, kc, vc = q[:, :, s:s + C], k[:, :, s:s + C], v[:, :, s:s + C]
        gc, bc = g[:, :, s:s + C], beta[:, :, s:s + C]
        n = qc.shape[2]
        G = gc.cumsum(-1)
        tril = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
        strict = tril & ~torch.eye(n, dtype=torch.bool, device=dev)
        Gam = (G[..., :, None] - G[..., None, :]).masked_fill(~tril, float('-inf')).exp()
        A = (bc[..., :, None] * (kc @ kc.transpose(-1, -2)) * Gam).masked_fill(~strict, 0.0)
        M = A + torch.eye(n, dtype=dt, device=dev)
        rhs = torch.cat([bc[..., None] * vc, (bc * G.exp())[..., None] * kc], -1)
        sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
        U = sol[..., :vc.shape[-1]] - sol[..., vc.shape[-1]:] @ S      # beta-scaled prediction errors
        outs.append((G.exp()[..., None] * qc) @ S + ((qc @ kc.transpose(-1, -2)) * Gam) @ U)
        S = G[..., -1].exp()[..., None, None] * S + (kc * (G[..., -1:] - G).exp()[..., None]).transpose(-1, -2) @ U
    return torch.cat(outs, 2), S


def gla_chunk(q, k, v, g, S, C=64):
    """Gated linear attention (Hebbian memory, no prediction error). Cheaper alternative."""
    dev = q.device
    outs = []
    for s in range(0, q.shape[2], C):
        qc, kc, vc, gc = q[:, :, s:s + C], k[:, :, s:s + C], v[:, :, s:s + C], g[:, :, s:s + C]
        n = qc.shape[2]
        G = gc.cumsum(-1)
        tril = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
        Gam = (G[..., :, None] - G[..., None, :]).masked_fill(~tril, float('-inf')).exp()
        outs.append((G.exp()[..., None] * qc) @ S + ((qc @ kc.transpose(-1, -2)) * Gam) @ vc)
        S = G[..., -1].exp()[..., None, None] * S + (kc * (G[..., -1:] - G).exp()[..., None]).transpose(-1, -2) @ vc
    return torch.cat(outs, 2), S


class ShortConv(nn.Module):
    """Depthwise causal conv with a carried cache, so streaming equals full-sequence processing."""
    def __init__(self, d, width=4):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d, 1, width) / math.sqrt(width))

    def forward(self, x, cache):
        xx = torch.cat([cache.to(x.dtype), x], 1)
        y = F.conv1d(xx.transpose(1, 2), self.w.to(x.dtype), groups=x.shape[-1]).transpose(1, 2)
        return y, xx[:, -(self.w.shape[-1] - 1):]


class Layer(nn.Module):
    def __init__(self, d, heads, dk, chunk=64, memory='delta'):
        super().__init__()
        self.h, self.dk, self.dv, self.chunk, self.memory = heads, dk, d // heads, chunk, memory
        self.norm = RMSNorm(d)
        self.q = nn.Linear(d, heads * dk, bias=False)
        self.k = nn.Linear(d, heads * dk, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, d, bias=False)
        self.beta = nn.Linear(d, heads)
        self.a = nn.Linear(d, heads)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, heads)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.logspace(-3, -1, heads))))
        self.convs = nn.ModuleList([ShortConv(n) for n in (heads * dk, heads * dk, d)])
        self.onorm = RMSNorm(self.dv)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp_norm = RMSNorm(d)
        self.mlp = SwiGLU(d)

    def init_state(self, B, device):
        return [torch.zeros(B, self.h, self.dk, self.dv, device=device)] + \
               [torch.zeros(B, 3, c.w.shape[0], device=device) for c in self.convs]

    def forward(self, x, state):
        S, *caches = state
        B, T, D = x.shape
        h = self.norm(x)
        qkv, new_caches = [], []
        for proj, conv, cache in zip((self.q, self.k, self.v), self.convs, caches):
            y, cache = conv(proj(h), cache)
            qkv.append(F.silu(y))
            new_caches.append(cache.float())
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k, v = (t.float() for t in qkv)
            hf = h.float()
            q = F.normalize(q.view(B, T, self.h, self.dk), dim=-1).transpose(1, 2) * self.dk ** -0.5
            k = F.normalize(k.view(B, T, self.h, self.dk), dim=-1).transpose(1, 2)
            v = v.view(B, T, self.h, self.dv).transpose(1, 2)
            g = (-self.A_log.exp() * F.softplus(F.linear(hf, self.a.weight.float(), self.a.bias.float()) + self.dt_bias)).transpose(1, 2)
            beta = torch.sigmoid(F.linear(hf, self.beta.weight.float(), self.beta.bias.float())).transpose(1, 2)
            if self.memory == 'delta':
                o, S = gdr_chunk(q, k, v, g, beta, S.float(), self.chunk)
            else:
                o, S = gla_chunk(q, k, v * beta[..., None], g, S.float(), self.chunk)
        o = self.onorm(o.transpose(1, 2).to(h.dtype)).reshape(B, T, D) * F.silu(self.gate(h))
        x = x + self.out(o)
        x = x + self.mlp(self.mlp_norm(x))
        return x, [S] + new_caches


class PCDeltaLM(nn.Module):
    def __init__(self, d=256, layers=4, heads=4, dk=64, chunk=64, memory='delta'):
        super().__init__()
        self.config = dict(d=d, layers=layers, heads=heads, dk=dk, chunk=chunk, memory=memory)
        self.emb = nn.Embedding(VOCAB, d)
        self.layers = nn.ModuleList([Layer(d, heads, dk, chunk, memory) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)

    def init_state(self, B, device=None):
        device = device or self.emb.weight.device
        return [l.init_state(B, device) for l in self.layers]

    def forward(self, x, state):
        h = self.emb(x)
        new = []
        for layer, st in zip(self.layers, state):
            h, st = layer(h, st)
            new.append(st)
        return self.head(self.norm(h)).float(), new


def build(preset='tiny', memory='delta', chunk=64, **overrides):
    cfg = dict(PRESETS[preset]); cfg.update(overrides)
    return PCDeltaLM(chunk=chunk, memory=memory, **cfg)
