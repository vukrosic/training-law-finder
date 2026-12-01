"""Repeats buy knowledge log-linearly; the learning-rate clock after the window takes it away.

    gain_bits = (a + b * ln k + c * ln(width/256) * ln k) / (1 + exp(q * (z + ln S_end)))

The numerator is what k repeats teach (log-linear in k, steeper for wider models). The denominator is the
forgetting curve of problems/forgetting: S_end = sum of the learning rate from the window end to the end of
training, z = theta . [1, ln(peak/8e-3), wd, min_lr_frac, ln(steps/1024), ln(width/256), ln(layers/8),
fwhi, ln(batch/64)], q = exp(ln q). 13 constants, fit from zero.
"""
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 13


def z(r):
    lp, ld = math.log(r["peak"] / 8e-3), math.log(r["width"] / 256)
    return np.array([1.0, lp, r["wd"], r["min_lr_frac"], math.log(r["steps"] / 1024), ld,
                     math.log(r["layers"] / 8), r["fwhi"], math.log(r["batch"] / 64)])


def gain(p, r):
    lk, ld = math.log(r["k_rep"]), math.log(r["width"] / 256)
    amp = p[10] + p[11] * lk + p[12] * ld * lk
    return amp / (1.0 + math.exp(min(50.0, math.exp(p[9]) * (z(r) @ np.asarray(p[:9]) + math.log(r["S_end"])))))


def fit(rows, y):
    start = np.r_[np.zeros(10), [0.0, 1.0, 0.0]]
    return least_squares(lambda p: [gain(p, r) - t for r, t in zip(rows, y)], start).x


def predict(params, row):
    return gain(params, row)
