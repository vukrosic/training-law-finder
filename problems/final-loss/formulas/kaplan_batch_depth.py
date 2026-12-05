"""Generalized Kaplan joint law with depth asymmetry, batch efficiency, and river-valley cooldown.

    lam   = peak * mean_lr_share
    N_eff = nonemb_params * layers^d_L
    D_eff = tokens / (batch / B_0 + B_0 / batch)
    L_0   = (A * N_eff^(-a) + B * D_eff^(-a))^g
    L     = L_0 + c * (ln(lam / p*(w)))^2 + m * min_lr_frac * sqrt(peak / p*(w))
    where p*(w) = exp(lp + k * (ln(width) - 5))

Four ideas (10 constants total, 2 fewer than lr_area.py):
1. Generalized Kaplan joint scaling (A * N_eff^-a + B * D_eff^-a)^g captures the N-D tradeoff
   across short-horizon runs without an extra cross-term constant (a_D) or floor constant (E).
2. Depth asymmetry (N_eff = N * layers^d_L, d_L ≈ -0.46): widening buys more capacity per parameter
   than stacking layers, fixing lr_area's overprediction at wide-deep (w=1024, L=12) and narrow-shallow (w=24, L=1).
3. Symmetric batch efficiency (D_eff = D / (B/B_0 + B_0/B), B_0 ≈ 80): unifies small-batch
   gradient noise (B < B_0) and McCandlish large-batch token saturation (B > B_0) in one constant.
4. River-valley cooldown penalty (m * min_lr_frac * sqrt(peak / p*(w))): unannealed runs stay in
   a late-step oscillation floor proportional to sqrt(peak / p*(w)) rather than a fixed additive offset.
"""
import functools
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 10


@functools.lru_cache(maxsize=None)
def mean_lr_share(sched, steps, warmup, decay, min_lr_frac):
    s = np.arange(steps)
    lr = np.ones(steps)
    if sched == "wsd":
        d0 = steps - int(round(decay * steps))
        m = s >= d0
        lr[m] = 1 - (1 - min_lr_frac) * (s[m] - d0 + 1) / (steps - d0)
    elif sched in ("cos", "cosrw"):
        p = (s - warmup) / max(1, steps - warmup)
        lr = min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + np.cos(np.pi * p))
    w = s < warmup
    lr[w] = (s[w] + 1) / warmup
    return float(lr.mean())


def cols(rows):
    return np.array([[
        math.log(r["nonemb_params"]),
        math.log(r["tokens"]),
        math.log(r["peak"] * mean_lr_share(r["sched"], r["steps"], r["warmup"], r["decay"], r["min_lr_frac"])),
        r["min_lr_frac"],
        math.log(r["width"]),
        math.log(r["batch"]),
        math.log(r["layers"]),
        math.log(r["peak"]),
    ] for r in rows])


def loss(p, X):
    a0, a, b0, g, c, lp, m, k, lnb0, dl = p
    lnN, lnD, lnlam, mlf, lnw, lnb, lnL, lnpk = X.T
    lnNeff = lnN + dl * lnL
    lnDeff = lnD - np.log(2.0 * np.cosh(lnb - lnb0))
    base = np.exp(g * np.logaddexp(a0 - a * lnNeff, b0 - a * lnDeff))
    lcenter = lp + k * (lnw - 5.0)
    bowl = c * (lnlam - lcenter) ** 2
    river = m * mlf * np.exp(0.5 * (lnpk - lcenter))
    return base + bowl + river


P0 = [10.0, 0.5, 12.0, 0.2, 0.05, math.log(0.01), 0.05, -0.64, math.log(64.0), -0.4]
LO = [-20.0, 0.01, -20.0, 0.01, 0.0, -12.0, -2.0, -3.0, 1.0, -2.0]
HI = [80.0, 10.0, 80.0, 3.0, 5.0, 2.0, 2.0, 3.0, 9.0, 2.0]


def fit(rows, y):
    X, y = cols(rows), np.array(y)
    return least_squares(lambda p: loss(p, X) - y, P0, bounds=(LO, HI)).x


def predict(params, row):
    return float(loss(params, cols([row]))[0])

