"""Published form to beat: Bethune et al. (arXiv 2502.06042) fit forgetting after fine-tuning as a power law in
fine-tuning tokens D and model size N, A D^b / N^a (their SFT law without the pretraining-data term). Here D is
replaced by the RL compute per weight, rl_flops / base_params, the number of processed tokens times 6 or 8.

    dloss = A * (rl_flops / base_params)^b / (base_params / 1e8)^a
"""
import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 3


def _pred(th, flops, n):
    log_a, b, a = th
    return np.exp(log_a + b * np.log(flops / n) - a * np.log(n / 1e8))


def fit(rows, y):
    f = np.array([r["rl_flops"] for r in rows])
    n = np.array([r["base_params"] for r in rows], dtype=float)
    res = least_squares(lambda th: _pred(th, f, n) - np.array(y), [np.log(1e-3), 0.5, 0.3])
    return res.x


def predict(params, row):
    return float(_pred(params, row["rl_flops"], float(row["base_params"])))
