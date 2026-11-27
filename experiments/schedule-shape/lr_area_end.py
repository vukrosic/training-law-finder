"""lr_area with its end term m * min_lr_frac replaced by an lr-noise term (schedule-shape study, 2026-11-27).

    end = EMA of lr(step) at the last step, time constant TAU steps (env END_TAU, default 50), per unit peak
    L = lr_area ... + kap * (peak * end / 0.01)^ge          (END=abs, default)
                    + kap * end                              (END=rel)
EXTRA=mlf keeps lr_area's m * min_lr_frac as well. Scored with core/score.py on problems/final-loss.
"""
import functools, math, os
import numpy as np
from scipy.optimize import least_squares

TAU = float(os.environ.get("END_TAU", "50")); FRAC = os.environ.get("END_FRAC")
MODE = os.environ.get("END", "abs"); EXTRA = os.environ.get("EXTRA", "")
CONSTANTS = 12 - (1 if MODE == 'none' else 0) + (1 if MODE == "abs" else 0) + (1 if EXTRA == "mlf" else 0)


@functools.lru_cache(maxsize=None)
def curve_stats(sched, steps, warmup, decay, min_lr_frac):
    s = np.arange(steps); lr = np.ones(steps)
    if sched == "wsd":
        d0 = steps - int(round(decay * steps)); m = s >= d0
        lr[m] = 1 - (1 - min_lr_frac) * (s[m] - d0 + 1) / (steps - d0)
    elif sched in ("cos", "cosrw"):
        p = (s - warmup) / max(1, steps - warmup); lr = min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + np.cos(np.pi * p))
    w = s < warmup; lr[w] = (s[w] + 1) / warmup
    tau = float(FRAC) * steps if FRAC else TAU
    wt = np.exp(-(steps - 1 - s) / tau); end = float((wt * lr).sum() / wt.sum())
    return float(lr.mean()), end


def cols(rows):
    out = []
    for r in rows:
        sh, end = curve_stats(r["sched"], r["steps"], r["warmup"], r["decay"], r["min_lr_frac"])
        out.append([math.log(r["nonemb_params"]), math.log(r["tokens"]), math.log(r["peak"] * sh), r["min_lr_frac"],
                    math.log(r["width"]), end, math.log(r["peak"] / 0.01)])
    return np.array(out)


def loss(p, X):
    E, a0, a, b0, b, c, lp, kap, k, g, h, aD = p[:12]; i = 12
    lnN, lnD, lnlam, mlf, lnw, end, lnpk = X.T
    data = np.exp(b0 - b * (lnD + h * (lnlam + 5)))
    size = np.exp(a0 - (a + aD * (lnD - 14)) * lnN)
    bowl = c * np.exp(g * (lnN - 13)) * (lnlam - lp - k * (lnw - 5)) ** 2
    if MODE == "abs":
        ge = p[i]; i += 1; term = kap * end * np.exp(ge * lnpk)
    elif MODE == "none":
        term = 0.0 * kap
    elif MODE == "sched":   # one free offset per schedule type would cost 2; here kap = offset for decayed runs
        term = kap * (end < 0.999)
    else:
        term = kap * end
    if EXTRA == "mlf":
        term = term + p[i] * mlf
    return E + size + data + bowl + term


P0 = [2.0, 3.0, 0.3, 3.0, 0.3, 0.05, math.log(0.01), 0.05, 0.0, 0.0, 0.0, 0.0] + ([1.0] if MODE == "abs" else []) + ([0.05] if EXTRA == "mlf" else [])
LO = [0, -20, 0, -20, 0, 0, -12, -2, -3, -1, -3, -1] + ([-3] if MODE == "abs" else []) + ([-2] if EXTRA == "mlf" else [])
HI = [10, 40, 3, 40, 3, 5, 2, 2, 3, 1, 3, 1] + ([3] if MODE == "abs" else []) + ([2] if EXTRA == "mlf" else [])


def fit(rows, y):
    X, y = cols(rows), np.array(y)
    return least_squares(lambda p: loss(p, X) - y, P0, bounds=(LO, HI)).x


def predict(params, row):
    return float(loss(params, cols([row]))[0])
