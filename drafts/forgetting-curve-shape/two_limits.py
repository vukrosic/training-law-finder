"""Two limits: the ratio clock with a forgetting constant that is the larger of a width limit and a learning-rate limit.

    kept = bound * S_pre / (S_pre + c * S_now)
    c    = (batch/64)^b * exp(g*wd) * max( A * (width/256)^a ,  L * (mean_lr/0.008)^l )

S_now   = sum of the learning rate from the end of the fact window to this reading (column S_now).
S_pre   = sum of the learning rate from step 0 to the end of the fact window, computed from the schedule settings.
mean_lr = S_now / (t_now + 1), the mean learning rate since the facts.
bound   = exp(-wd * S_now), the cumulative weight decay bound of Bordt et al. (ICML 2025), no fitted constant.

6 constants: ln A, a, ln L, l, g, b. Narrow models sit on the width limit, where the learning rate cancels out of
the curve. Wide models sit on the learning-rate limit, where the width cancels out.
"""
import functools
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 6
STARTS = [[2.2, -0.7, 2.5, 0.5, 0.6, -0.25], [2.4, -0.6, 1.5, 0.7, 0.6, -0.3], [2.0, -1.0, 2.0, 0.7, 0.6, -0.3]]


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
    return {"ld": np.array([math.log(r["width"] / 256) for r in rows]),
            "lm": np.array([math.log(r["S_now"] / (r["t_now"] + 1) / 8e-3) for r in rows]),
            "wd": np.array([r["wd"] for r in rows]),
            "lb": np.array([math.log(r["batch"] / 64) for r in rows]),
            "rho": np.array([math.log(r["S_now"] / s_pre(r)) for r in rows]),
            "bound": np.array([math.exp(-r["wd"] * r["S_now"]) for r in rows])}


def kept(p, d):
    lnc = np.maximum(p[0] + p[1] * d["ld"], p[2] + p[3] * d["lm"]) + p[4] * d["wd"] + p[5] * d["lb"]
    return d["bound"] / (1.0 + np.exp(np.clip(lnc + d["rho"], -50, 50)))


def fit(rows, y):
    d, y = cols(rows), np.asarray(y)
    best = None
    for s in STARTS:
        res = least_squares(lambda p: kept(p, d) - y, np.array(s))
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def predict(params, row):
    return float(kept(params, cols([row]))[0])
