"""A fact is learned along an S-curve in ln k, and the model settings move the middle of the curve.

    fact_bits = top / (1 + exp((ln k - m) / s)) + bottom
    m   = theta . [1, ln(P/1e6), ln(steps/2000), ln(N/1000), muon]
    top = t0 + t1 * ln(N/1000)

k = repeat count (k_rep), P = nonemb_params, N = n_facts, muon = 1 for Muon and 0 for Adam,
s = exp(ln s). m is the ln of the repeat count at which half the loss is gone. 9 constants.
"""
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 9


def x(r):
    return np.array([1.0, math.log(r["nonemb_params"] / 1e6), math.log(r["steps"] / 2000),
                     math.log(r["n_facts"] / 1000), float(r["opt"] == "muon")])


def bits(p, r):
    m = x(r) @ np.asarray(p[:5])
    top = p[5] + p[6] * math.log(r["n_facts"] / 1000)
    return top / (1.0 + math.exp(min(50.0, (math.log(r["k_rep"]) - m) / math.exp(p[7])))) + p[8]


def fit(rows, y):
    start = [3.0, 0, 0, 0, 0, 15.0, -2.0, 0.0, 0.5]
    return least_squares(lambda p: [bits(p, r) - t for r, t in zip(rows, y)], start).x


def predict(params, row):
    return bits(params, row)
