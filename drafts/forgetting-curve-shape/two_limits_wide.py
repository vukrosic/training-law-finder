"""Two limits, wide variant: the learning-rate limit also rises with the fourth root of the width.

    kept = bound * S_pre / (S_pre + c * S_now)
    c    = (batch/64)^b * exp(g*wd) * max( A * (width/256)^a ,  L * ((mean_lr/0.008) * (width/256)^0.25)^l )

Everything else is two_limits.py. 6 fitted constants: ln A, a, ln L, l, g, b. The power 0.25 is not fitted, but it
was picked by hand from 0.25, 0.5 and 1, so by rule 2 it counts as a seventh constant. It lowers score 1 by 0.0017
(0.0526 to 0.0509), below the 0.005 a constant must earn. This file is a registered guess for the grid-4 test, not
a leaderboard entry: it lowers the error of widths 1024 and 2048 and leaves widths 384 to 768 unchanged.
"""
import functools
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 6
WIDTH_POWER = 0.25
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
    lnc = np.maximum(p[0] + p[1] * d["ld"], p[2] + p[3] * (d["lm"] + WIDTH_POWER * d["ld"])) + p[4] * d["wd"] + p[5] * d["lb"]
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
