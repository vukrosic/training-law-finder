"""Optimizer experiments for lm-tiny: the baseline train.py plus env knobs (OPT, SINK, LR_*, MUON_MOM, ...;
see the constants below). Every row of runs.tsv is one run of this file with the knobs in its last column.
From speedrun/tracks/lm-tiny/: OPT=sink SINK=3 LR_MUON=0.1 MUON_MOM=0.5 experiments/optimizer/run.sh label 1e14

Baseline docs: train a small GPT on FineWeb-Edu until the FLOP budget is used, then report validation bpb.

    python3 train.py                  # from speedrun/tracks/lm-tiny/, after python3 prepare_data.py
    python3 train.py --budget 1e12 --val-docs 100   # search run: small budget, first 100 validation documents
    python3 train.py --record         # record run: also counts every step on this device, saves the
                                      # 16 MB artifact (out/model.xz) and scores the model loaded from it

FLOPs: one step is counted on the meta device before training (common/flops.py, every op charged, cached).

Model: RMSNorm, RoPE, QK-norm, SwiGLU, no biases, untied head. Muon on block matrices, Adam on the rest.
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRACK = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(TRACK, "eval.py")):  # a copy in records/<run>/ finds the track folder
    TRACK = os.path.dirname(TRACK)
sys.path[:0] = [TRACK, os.path.join(os.path.dirname(os.path.dirname(TRACK)), "common")]  # eval.py, common/flops.py
import eval as ev  # noqa: E402
import flops  # noqa: E402

BUDGET = 1e14  # the speedrun budget, in FLOPs (README.md)
E = lambda k, d: type(d)(os.environ.get(k, d))
VOCAB, BOS = E("VOCAB", 1024), 1
TOK_DIR = ev.DATA if VOCAB == 1024 else os.path.join(ev.DATA, f"sp{VOCAB}")
D_MODEL, N_LAYERS, N_HEADS, D_MLP = E("D_MODEL", 192), E("N_LAYERS", 4), E("N_HEADS", 3), E("D_MLP", 512)
SEQ_LEN, BATCH = E("SEQ_LEN", 256), E("BATCH", 64)
MICRO = E("MICRO", 32)
LR_MUON, LR_EMBED, LR_HEAD, LR_SCALAR = E("LR_MUON", 0.05), E("LR_EMBED", 0.6), E("LR_HEAD", 0.008), E("LR_SCALAR", 0.04)
COOLDOWN = E("COOLDOWN", 0.4)
WARMUP = E("WARMUP", 0.0)  # fraction of steps with linear lr warmup
OPT = E("OPT", "muon")  # muon | normuon | adamuon | adam (block matrices)
MUON_MOM = E("MUON_MOM", 0.95)
NESTEROV = E("NESTEROV", 1)
SINK = E("SINK", 3)  # OPT=sink: rounds of row then column rescaling of the orthogonal update
NU = E("NU", -1.0)  # >=0: quasi-hyperbolic momentum, update direction = (1-NU) g + NU buf (Nesterov: NU = momentum)
NS_STEPS = E("NS_STEPS", 5)
NS_COEF = E("NS_COEF", "jordan")  # jordan | polar (Polar Express per-step coefficients)
WD = E("WD", 0.0)  # decoupled weight decay on block matrices, times lr
CAUTIOUS = E("CAUTIOUS", 0)  # zero update entries whose sign disagrees with the gradient
BETA2 = E("BETA2", 0.95)  # normuon / adamuon second moment
ADAM_B1, ADAM_B2 = E("ADAM_B1", 0.8), E("ADAM_B2", 0.95)
HEAD_MUON = E("HEAD_MUON", 0)  # 1: head matrix trained by the block optimizer
TIE = E("TIE", 0)
GAMMA = E("GAMMA", 0.0)  # MARS-style: gradient + GAMMA * (gradient - previous gradient) before momentum
MOM_END = E("MOM_END", -1.0)  # >=0: Muon momentum moves from MUON_MOM to MOM_END (MOM_SCHED lin: over steps; lr: with lr scale)
MOM_SCHED = E("MOM_SCHED", "lin")
POSTMOM = E("POSTMOM", 0)  # 1: orthogonalize each gradient first, then take momentum of the orthogonal updates
MAG = E("MAG", 0.0)  # update times (|m| / running mean |m|)^MAG per matrix, clamped to [0.5, 2]
BLEND = E("BLEND", 0.0)  # update = (1-BLEND) NS(m) + BLEND m rescaled to the same norm
LR_ATTN, LR_MLP = E("LR_ATTN", 1.0), E("LR_MLP", 1.0)  # multipliers on LR_MUON
SCALE_RULE = E("SCALE_RULE", "max")  # max: sqrt(max(1, rows/cols)); ratio: sqrt(rows/cols); one: 1
DECAY = E("DECAY", "lin")  # cooldown shape: lin | cos | sqrt
FLOOR = E("FLOOR", 0.0)
SH_B2, SH_EVERY, SH_EPS, SH_POW = E("SH_B2", 0.95), E("SH_EVERY", 10), E("SH_EPS", 1e-3), E("SH_POW", 0.25)  # OPT=shampoo
SH_SRC = E("SH_SRC", "g")  # statistics from g (gradient) or m (momentum)  # final lr as a fraction of the peak
PRE_SINK = E("PRE_SINK", 0)  # rounds of row/column RMS normalization of the momentum before Newton-Schulz
SIGN = E("SIGN", 0)  # OPT=sinkonly: start from sign(m) instead of m
WN_SCALE = E("WN_SCALE", 1.0)  # WNORM target = starting row norm x WN_SCALE
WNORM = E("WNORM", 0)  # after each step: 1 = every block-matrix row to norm R, 2 = rows longer than R cut to R
SINK_P = E("SINK_P", 1.0)  # exponent on the row/column RMS divisor (1 = full normalization, 0.5 = half way)
ALT = E("ALT", 0)  # OPT=sink: then ALT more rounds of (2 converging Newton-Schulz steps, Sinkhorn)
EMA = E("EMA", 0.0)  # >0: evaluate an average of the weights, decay EMA, started at the start of the cooldown
SCALE_MATCH = E("SCALE_MATCH", 0)  # 1: scale update to RMS 0.2 (Moonlight) instead of sqrt(max(1, rows/cols))


class Rotary(nn.Module):
    def __init__(self, dim, max_len=4096):
        super().__init__()
        f = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        a = torch.outer(torch.arange(max_len).float(), f)
        self.register_buffer("cos", a.cos(), persistent=False)
        self.register_buffer("sin", a.sin(), persistent=False)

    def forward(self, x):  # x: B, H, T, hd
        T = x.size(2)
        c, s = self.cos[:T].to(x.dtype), self.sin[:T].to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        hd = D_MODEL // N_HEADS
        self.n1, self.n2 = nn.RMSNorm(D_MODEL), nn.RMSNorm(D_MODEL)
        self.q, self.k, self.v, self.o = (nn.Linear(D_MODEL, D_MODEL, bias=False) for _ in range(4))
        self.qn, self.kn = nn.RMSNorm(hd), nn.RMSNorm(hd)
        self.rope = Rotary(hd)
        self.w1, self.w3 = nn.Linear(D_MODEL, D_MLP, bias=False), nn.Linear(D_MODEL, D_MLP, bias=False)
        self.w2 = nn.Linear(D_MLP, D_MODEL, bias=False)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.w2.weight)

    def forward(self, x):
        B, T, _ = x.shape
        h = self.n1(x)
        q, k, v = (f(h).view(B, T, N_HEADS, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        q, k = self.rope(self.qn(q)), self.rope(self.kn(k))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).reshape(B, T, D_MODEL))
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_MODEL)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYERS))
        self.norm = nn.RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)
        nn.init.zeros_(self.head.weight)
        if TIE:
            self.head.weight = self.embed.weight

    def forward(self, idx):
        x = self.embed(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


POLAR = [(8.28721201814563, -23.595886519098837, 17.300387312530933),
         (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
         (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
         (3.3184196573706015, -2.488488024314874, 0.51004894012372),
         (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
         (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
         (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
         (1.875, -1.25, 0.375)]


def inv_root(M, pw, eps):
    """(M + eps * max eigenvalue * I)^(-pw) for a symmetric PSD matrix, by eigh (on cpu when M is on mps)."""
    dev = M.device
    A = M.float().cpu() if dev.type == "mps" else M.float()
    w, Q = torch.linalg.eigh(A)
    w = w.clamp_min(0) + eps * w.max().clamp_min(1e-30)
    return ((Q * w.pow(-pw)) @ Q.T).to(dev)


def sinkhorn(u, rounds, pw=1.0):
    """Rows then columns to equal RMS, `rounds` times, total norm kept."""
    n0 = u.norm()
    for _ in range(rounds):
        u = u / (u.square().mean(1, keepdim=True).sqrt() + 1e-10).pow(pw)
        u = u / (u.square().mean(0, keepdim=True).sqrt() + 1e-10).pow(pw)
    return u * (n0 / (u.norm() + 1e-10))


def fine_ns(u, steps=2):
    """Pull singular values of a near-orthogonal u back to 1 (fixed point 1 of 1.875x - 1.25x^3 + 0.375x^5)."""
    X = u * (min(u.shape) ** 0.5 / (u.norm() + 1e-10))
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = 1.875 * X + (-1.25 * A + 0.375 * A @ A) @ X
    return X.T if tall else X


def newton_schulz(G, steps=NS_STEPS):
    """Approximate the nearest orthogonal matrix to G (Muon, Keller Jordan 2024)."""
    X = G / (G.norm() * (1.01 if NS_COEF == "polar" else 1) + 1e-7)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    for i in range(steps):
        a, b, c = POLAR[min(i, 7)] if NS_COEF == "polar" else (3.4445, -4.7750, 2.0315)
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                st = self.state[p]
                buf = st.setdefault("buf", torch.zeros_like(p))
                gr = p.grad
                if GAMMA:
                    prev = st.setdefault("prev", torch.zeros_like(p))
                    gr = gr + GAMMA * (gr - prev)
                    prev.copy_(p.grad)
                if POSTMOM:
                    gr = newton_schulz(gr).to(p.dtype)
                buf.lerp_(gr, 1 - g["momentum"])
                m = gr.lerp(buf, NU if NU >= 0 else g["momentum"]) if NESTEROV else buf
                if OPT == "adam":
                    v = st.setdefault("v", torch.zeros_like(p))
                    st["t"] = st.get("t", 0) + 1
                    v.lerp_(p.grad.square(), 1 - BETA2)
                    u = (buf / (1 - g["momentum"] ** st["t"])) / ((v / (1 - BETA2 ** st["t"])).sqrt() + 1e-10)
                    u = u * 0.2 / (u.square().mean().sqrt() + 1e-10)
                    scale = 1.0
                else:
                    if OPT == "shampoo":  # running row and column covariances, inverse 4th roots, Muon-size update
                        G = (p.grad if SH_SRC == "g" else m).float()
                        L = st.setdefault("L", torch.zeros(p.size(0), p.size(0), device=p.device))
                        R = st.setdefault("R", torch.zeros(p.size(1), p.size(1), device=p.device))
                        L.lerp_(G @ G.T, 1 - SH_B2)
                        R.lerp_(G.T @ G, 1 - SH_B2)
                        st["n"] = st.get("n", 0) + 1
                        if st["n"] % SH_EVERY == 1 or SH_EVERY == 1:
                            st["PL"], st["PR"] = inv_root(L, SH_POW, SH_EPS), inv_root(R, SH_POW, SH_EPS)
                        u = st["PL"] @ m.float() @ st["PR"]
                        u = (u * (min(p.shape) ** 0.5 / (u.norm() + 1e-10))).to(p.dtype)
                    else:
                        if OPT == "sinkonly":  # no Newton-Schulz: balance rows and columns of m (or sign(m)) only
                            u = sinkhorn(m.sign() if SIGN else m, SINK)
                            u = u * (min(p.shape) ** 0.5 / (u.norm() + 1e-10))
                        else:
                            u = m if POSTMOM else newton_schulz(sinkhorn(m, PRE_SINK) if PRE_SINK else m).to(p.dtype)
                    if BLEND:
                        u = (1 - BLEND) * u + BLEND * m * (u.norm() / (m.norm() + 1e-10))
                    if MAG:
                        n = m.norm()
                        st["t2"] = st.get("t2", 0) + 1
                        avg = st.setdefault("navg", torch.zeros((), device=p.device))
                        avg.lerp_(n, 0.1)
                        u = u * (n / (avg / (1 - 0.9 ** st["t2"]) + 1e-10)).pow(MAG).clamp(0.5, 2.0)
                    if OPT == "normuon":  # per-row second moment of the orthogonal update (NorMuon)
                        v = st.setdefault("v", torch.zeros(p.size(0), 1, device=p.device))
                        v.lerp_(u.square().mean(1, keepdim=True), 1 - BETA2)
                        n0 = u.norm()
                        u = u / (v.sqrt() + 1e-10)
                        u = u * (n0 / (u.norm() + 1e-10))
                    elif OPT == "sink" and SINK_P != 1.0:
                        u = sinkhorn(u, SINK, SINK_P)
                    elif OPT in ("rownorm", "colnorm", "sink"):  # equalize row (output) and/or column (input) sizes, no state
                        n0 = u.norm()
                        for _ in range(SINK if OPT == "sink" else 1):
                            if OPT != "colnorm":
                                u = u / (u.square().mean(1, keepdim=True).sqrt() + 1e-10)
                            if OPT != "rownorm":
                                u = u / (u.square().mean(0, keepdim=True).sqrt() + 1e-10)
                        u = u * (n0 / (u.norm() + 1e-10))
                        for _ in range(ALT if OPT == "sink" else 0):
                            u = sinkhorn(newton_schulz(u).to(p.dtype), SINK)
                    elif OPT == "adamuon":  # elementwise second moment of the orthogonal update (AdaMuon)
                        v = st.setdefault("v", torch.zeros_like(p))
                        v.lerp_(u.square(), 1 - BETA2)
                        u = u / (v.sqrt() + 1e-8)
                        u = u * 0.2 * math.sqrt(p.numel()) / (u.norm() + 1e-10)
                    scale = 0.2 * math.sqrt(max(p.shape)) if SCALE_MATCH else max(1, p.size(0) / p.size(1)) ** 0.5
                    if SCALE_RULE == "ratio":
                        scale = (p.size(0) / p.size(1)) ** 0.5
                    elif SCALE_RULE == "one":
                        scale = 1.0
                    if OPT == "adamuon":
                        scale = 1.0
                if CAUTIOUS:
                    mask = (u * p.grad > 0).to(u.dtype)
                    u = u * mask / mask.mean().clamp_min(1e-3)
                if WD:
                    p.mul_(1 - g["lr"] * WD)
                p.add_(u, alpha=-g["lr"] * scale)
                if WNORM:  # rows on a sphere (1) or inside a ball (2) of radius WN_SCALE x default-init row norm 1/sqrt(3)
                    r, R = p.norm(dim=1, keepdim=True), WN_SCALE / 3 ** 0.5
                    p.mul_(R / (r + 1e-10) if WNORM == 1 else (R / (r + 1e-10)).clamp_max(1.0))


class Batches:
    """Reads the fixed training stream in order: batch i is the next BATCH*SEQ_LEN+1 tokens."""

    def __init__(self):
        d = TOK_DIR
        self.shards = [np.memmap(os.path.join(d, f), dtype=np.uint16, mode="r")
                       for f in sorted(os.listdir(d)) if f.startswith("train_") and f.endswith(".bin")]
        self.shard, self.pos = 0, 0

    def next(self, device):
        need, parts = BATCH * SEQ_LEN + 1, []
        while need:
            s = self.shards[self.shard]
            take = min(need, len(s) - self.pos)
            parts.append(s[self.pos:self.pos + take])
            need -= take
            self.pos += take
            if self.pos == len(s):
                assert self.shard + 1 < len(self.shards), "training stream used up"
                self.shard, self.pos = self.shard + 1, 0
        self.pos -= 1  # the last target is the next batch's first input
        if self.pos < 0:
            self.shard, self.pos = self.shard - 1, len(self.shards[self.shard - 1]) - 1
        t = torch.from_numpy(np.concatenate(parts).astype(np.int64))
        x, y = t[:-1].view(BATCH, SEQ_LEN), t[1:].view(BATCH, SEQ_LEN)
        return x.to(device), y.to(device)


def build():
    model = GPT()
    blocks = [p for n, p in model.named_parameters() if p.ndim == 2 and n.startswith("blocks.")]
    attn = [p for n, p in model.named_parameters() if p.ndim == 2 and n.startswith("blocks.") and n.split(".")[2] in "qkvo"]
    mlp = [p for n, p in model.named_parameters() if p.ndim == 2 and n.startswith("blocks.") and n.split(".")[2] in ("w1", "w2", "w3")]
    assert len(attn) + len(mlp) == len(blocks)
    scalars = [p for n, p in model.named_parameters() if p.ndim < 2]
    groups = [dict(params=[model.embed.weight], lr=LR_EMBED)]
    if HEAD_MUON and not TIE:
        muon = Muon([dict(params=blocks, lr=LR_MUON), dict(params=[model.head.weight], lr=LR_HEAD)], lr=LR_MUON, momentum=MUON_MOM)
    else:
        muon = Muon([dict(params=attn, lr=LR_MUON * LR_ATTN), dict(params=mlp, lr=LR_MUON * LR_MLP)], lr=LR_MUON, momentum=MUON_MOM)
        if not TIE:
            groups.append(dict(params=[model.head.weight], lr=LR_HEAD))
    adam = torch.optim.Adam(groups + [dict(params=scalars, lr=LR_SCALAR)], betas=(ADAM_B1, ADAM_B2), eps=1e-10)
    return model, [muon, adam]


def autocast(device, dtype):
    return contextlib.nullcontext() if dtype == torch.float32 else torch.autocast(device, dtype=dtype)


def train_step(model, opts, x, y, dtype):
    total = 0.0
    for xm, ym in zip(x.split(MICRO), y.split(MICRO)):
        with autocast(x.device.type, dtype):
            loss = F.cross_entropy(model(xm).float().flatten(0, 1), ym.flatten()) * len(xm) / len(x)
        loss.backward()
        total = total + loss.detach()
    for o in opts:
        o.step()
    if EMA > 0:  # counted with the step: copy (decay 0) before the cooldown, average during it
        if not hasattr(model, "ema"):
            model.ema = [p.detach().clone() for p in model.parameters()]
        with torch.no_grad():
            for e, p in zip(model.ema, model.parameters()):
                e.lerp_(p, 1 - getattr(model, "ema_decay", EMA))
    model.zero_grad(set_to_none=True)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--full-count", action="store_true",
                    help="also count every op of every step on this device (about 2%% slower); needed only for "
                         "entries with FFT, decompositions, sorts, scans or scatters")
    ap.add_argument("--record", action="store_true",
                    help="record run: --full-count, save the 16 MB artifact, score the model loaded from it")
    ap.add_argument("--val-docs", type=int, default=0,
                    help="score only the first N validation documents (fast, for search; not a record)")
    args = ap.parse_args()
    assert not (args.record and args.val_docs), "a record is scored on the whole validation set"
    full = args.full_count or args.record
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    torch.manual_seed(0)
    model, opts = build()  # built on cpu so the starting weights are the same on every machine
    model.to(device)
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    n_params = sum(p.numel() for p in model.parameters())
    n_matmul = n_params - model.embed.weight.numel()
    print(f"device {device}, params {n_params:,} ({n_matmul:,} without the embedding), budget {args.budget:.3g} FLOPs")

    # Fast count: one step on the meta device, every op charged (common/flops.py), cached per code and shape.
    t = time.time()
    step_flops, rep = flops.fast_count(build, train_step, (BATCH, SEQ_LEN), key=flops.code_key(sys.modules[__name__]),
                                       cache=os.path.join(ev.OUT, "flops_cache.json"))
    n_steps = int(args.budget // step_flops)
    tokens = n_steps * BATCH * SEQ_LEN
    est, est_attn = flops.estimate_6nd(n_matmul, tokens, SEQ_LEN, D_MODEL, N_LAYERS)
    print(f"FLOPs per step {step_flops:.4g} (fast count, {time.time() - t:.2f}s), steps {n_steps}, tokens {tokens:,}; "
          f"total {n_steps * step_flops:.4g}, 6ND {est:.4g}, 6ND + attention {est_attn:.4g}")
    if rep["nonstandard"] and not full:
        print(f"WARNING: non-standard ops {sorted(rep['nonstandard'])}: the fast count charges them by formula on "
              f"the meta device; run with --full-count to see your real budget")
    elif not rep["nonstandard"]:
        print("standard ops, fast count is exact")

    meter = flops.Meter() if full else None
    data = Batches()
    t0 = time.time()
    for i in range(n_steps):
        c = min(1.0, (1 - i / n_steps) / COOLDOWN)  # 1 before cooldown, falls to 0 at the end
        c = {"lin": c, "cos": 0.5 - 0.5 * math.cos(math.pi * c), "sqrt": 1 - math.sqrt(1 - c)}[DECAY]
        scale = min(FLOOR + (1 - FLOOR) * c, (i + 1) / max(1, WARMUP * n_steps))
        if MOM_END >= 0:
            f = i / max(1, n_steps - 1) if MOM_SCHED == "lin" else 1 - c
            for g in opts[0].param_groups:
                g["momentum"] = MUON_MOM + (MOM_END - MUON_MOM) * f
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * scale
        model.ema_decay = EMA if c < 1 else 0.0
        x, y = data.next(device)
        with meter.step() if meter else contextlib.nullcontext():
            loss = train_step(model, opts, x, y, dtype)
        if i % 100 == 0 or i == n_steps - 1:
            print(f"step {i}/{n_steps} loss {loss.item():.4f} flops {(i + 1) * step_flops:.4g} "
                  f"time {time.time() - t0:.0f}s", flush=True)
    if device == "mps":
        torch.mps.synchronize()
    train_time = time.time() - t0
    used = n_steps * step_flops
    result = dict(flops=float(f"{used:.6g}"), budget=args.budget, counter=flops.COUNTER, steps=n_steps,
                  tokens=tokens, params=n_params, device=device, train_seconds=round(train_time, 1))
    if meter:
        diff = meter.total / used - 1
        print(f"full count {meter.total:.4g} ({diff:+.2%} vs fast) " + json.dumps(meter.report()))
        if abs(diff) > 0.01:  # README: past 1% the full count is the score
            used = meter.total
        result.update(flops=float(f"{used:.6g}"), full_count=float(f"{meter.total:.6g}"))
    assert used <= args.budget, f"{used:.4g} FLOPs, over the budget {args.budget:.3g}"

    if EMA > 0:
        with torch.no_grad():
            for e, p in zip(model.ema, model.parameters()):
                p.copy_(e)
    if args.record:  # the scored model is the one loaded back from the 16 MB artifact (eval.py)
        path = os.path.join(ev.OUT, "model.xz")
        size = ev.save_artifact(path, {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                [os.path.abspath(__file__)], os.path.join(TOK_DIR, f"sp{VOCAB}.model"))
        print(f"artifact {os.path.relpath(path, TRACK)}: {size:,} bytes (limit {ev.SIZE_LIMIT:,})")
        assert size <= ev.SIZE_LIMIT, "artifact over the size limit"
        model = build()[0]
        model.load_state_dict(ev.load_artifact(path)["state"])
        model.to(device)
        result["artifact_bytes"] = size
    del opts
    model.zero_grad(set_to_none=True)
    if device == "mps":
        torch.mps.empty_cache()
    torch.set_grad_enabled(False)
    model.float().eval()  # float32: bf16 eval on mps gives NaN
    t1 = time.time()
    docs = ev.val_docs()
    val = np.fromfile(os.path.join(TOK_DIR, "val.bin"), dtype=np.uint16)
    if args.val_docs:  # the stream up to the BOS of document N+1: the same bpb rule on fewer documents
        docs = docs[:args.val_docs]
        bos = np.flatnonzero(val == BOS)
        val = val[:bos[args.val_docs]] if args.val_docs < len(bos) else val
    nats = ev.total_nats(model, val, SEQ_LEN, device)
    n_bytes = ev.val_bytes(docs)
    result = dict(val_bpb=round(ev.bpb(nats, n_bytes), 4), **result, eval_seconds=round(time.time() - t1, 1),
                  val_docs=len(docs), val_tokens=len(val) - 1, val_bytes=n_bytes, nonstandard_ops=sorted(rep["nonstandard"]))
    print("result " + json.dumps(result))


if __name__ == "__main__":
    main()
