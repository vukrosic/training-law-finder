"""Published law to beat: the ScaleRL sigmoid in RL compute (arXiv 2510.13786), written for the gain.

    acc(C) = acc0 + (A - acc0) / (1 + (Cmid / C)^B),  so  dacc = (A - acc0) / (1 + (Cmid / C)^B)

A = accuracy ceiling, Cmid = compute at half the gain, B = steepness. C = rl_flops. acc0 is the base model's
accuracy, known before training. Settings other than compute are ignored, as in the paper's fits per recipe.
"""
import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 3


def _pred(th, acc0, c):
    a, log_cmid, b = th
    return (a - acc0) / (1.0 + np.exp(b * (log_cmid - np.log(c))))


def fit(rows, y):
    acc0 = np.array([r["acc0"] for r in rows])
    c = np.array([r["rl_flops"] for r in rows])
    res = least_squares(lambda th: _pred(th, acc0, c) - np.array(y), [0.5, np.log(np.median(c)), 1.0],
                        bounds=([0, 0, 0.05], [1, 80, 10]))
    return res.x


def predict(params, row):
    return float(_pred(params, row["acc0"], row["rl_flops"]))
