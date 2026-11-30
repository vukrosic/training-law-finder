"""Annealing law of Tissue et al. 2024 (arXiv:2408.11029) with a Chinchilla model-size term.

    L = E + A / N^a + B * S1^(-alpha) - C * S2

S1 = sum of the learning rate over the run (the "forward area").
S2 = sum over steps i of sum over k <= i of (lr[k-1] - lr[k]) * LAMBDA^(i-k) (the "annealing area":
     how much the learning rate has come down, with a delay). LAMBDA = 0.999 as in the paper.
N = non-embedding parameters. The paper fits one model size; the A / N^a term is added here so that one
set of constants can cover every width. 6 constants.

    python3 core/score.py final-loss literature/checks/annealing_law.py
"""
import functools
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 6
LAMBDA = 0.999


@functools.lru_cache(maxsize=None)
def areas(sched, steps, warmup, decay, min_lr_frac):
    """S1 and S2 for peak learning rate 1; both scale with the peak."""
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
    drop = np.zeros(steps)
    drop[1:] = lr[:-1] - lr[1:]
    drop[: warmup + 1] = 0.0            # the paper counts the fall after warmup only
    m_i, s2 = 0.0, 0.0
    for d in drop:
        m_i = LAMBDA * m_i + d
        s2 += m_i
    return float(lr.sum()), float(s2)


def cols(rows):
    out = []
    for r in rows:
        s1, s2 = areas(r["sched"], r["steps"], r["warmup"], r["decay"], r["min_lr_frac"])
        out.append([math.log(r["nonemb_params"]), math.log(r["peak"] * s1), r["peak"] * s2])
    return np.array(out)


def loss(p, X):
    E, a0, a, b0, alpha, C = p
    lnN, lnS1, S2 = X.T
    return E + np.exp(a0 - a * lnN) + np.exp(b0 - alpha * lnS1) - C * S2


def fit(rows, y):
    X, y = cols(rows), np.array(y)
    return least_squares(lambda p: loss(p, X) - y, [2.0, 3.0, 0.3, 0.0, 0.5, 0.1],
                         bounds=([0, -20, 0, -20, 0, -50], [10, 40, 3, 40, 5, 50])).x


def predict(params, row):
    return float(loss(params, cols([row]))[0])
