"""Ratio clock: the share kept depends on the learning-rate sum after the facts divided by the sum before them.

    kept = bound * S_pre / (S_pre + c * S_now)

S_now  = sum of the learning rate from the end of the fact window to this reading (column S_now).
S_pre  = sum of the learning rate from step 0 to the end of the fact window, computed from the schedule settings.
bound  = exp(-wd * S_now), the cumulative weight decay bound of Bordt et al. (ICML 2025), no fitted constant.
ln c   = c0 + c1*wd + c2*ln(width/256) + c3*ln(width/256)^2 + c4*ln(batch/64)

5 constants. There is no term for the peak learning rate, the number of steps or the window position:
S_now / S_pre already holds them. The curve shape is a hyperbola in S_now (steepness fixed at 1).
"""
import functools
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 5


@functools.lru_cache(maxsize=None)
def share_sum(sched, steps, warmup, decay, min_lr_frac):
    """Running sum of the learning rate as a share of the peak, for every step (the schedule in the training code)."""
    s = np.arange(steps)
    lr = np.ones(steps)
    if sched == "wsd":
        d0 = steps - int(round(decay * steps))
        m = s >= d0
        lr[m] = 1 - (1 - min_lr_frac) * (s[m] - d0 + 1) / (steps - d0)
    elif sched == "cos":
        lr = min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + np.cos(np.pi * (s - warmup) / max(1, steps - warmup)))
    w = s < warmup
    lr[w] = (s[w] + 1) / warmup
    return np.cumsum(lr)


def s_pre(r):
    cs = share_sum(r["sched"], r["steps"], r["warmup"], r["decay"], r["min_lr_frac"])
    return r["peak"] * float(cs[r["steps"] - r["n_after"] - 1])


def cols(rows):
    ld = np.array([math.log(r["width"] / 256) for r in rows])
    X = np.column_stack([np.ones(len(rows)), [r["wd"] for r in rows], ld, ld * ld,
                         [math.log(r["batch"] / 64) for r in rows]])
    rho = np.array([math.log(r["S_now"] / s_pre(r)) for r in rows])
    bound = np.array([math.exp(-r["wd"] * r["S_now"]) for r in rows])
    return X, rho, bound


def kept(p, X, rho, bound):
    return bound / (1.0 + np.exp(np.clip(X @ np.asarray(p) + rho, -50, 50)))


def fit(rows, y):
    X, rho, bound = cols(rows)
    return least_squares(lambda p: kept(p, X, rho, bound) - np.asarray(y), np.zeros(5)).x


def predict(params, row):
    X, rho, bound = cols([row])
    return float(kept(params, X, rho, bound)[0])
