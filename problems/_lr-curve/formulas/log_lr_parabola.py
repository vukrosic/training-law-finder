"""Each sweep is a parabola in log learning rate; its floor, center and steepness come from the knobs.

    x = ln peak
    L = base + exp(c0 + c1 * (ln width - 5) + c2 * ln layers) * (x - v)^2
    base = b0 + b1 * (ln N - 13) + b2 * (ln D - 16)
    v    = v0 + v1 * (ln width - 5) + v2 * ln layers + v3 * (ln D - 16)
N = non-embedding parameters, D = training tokens (batch x seq x steps). 10 constants.
The plain baseline: no schedule term, a symmetric bowl, every knob entering linearly in log space.
"""
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 10


def cols(rows):
    return np.array([[math.log(r["peak"]), math.log(r["nonemb_params"]) - 13, math.log(r["tokens"]) - 16,
                      math.log(r["width"]) - 5, math.log(r["layers"])] for r in rows])


def loss(p, X):
    b0, b1, b2, v0, v1, v2, v3, c0, c1, c2 = p
    x, lnN, lnD, lnw, lnL = X.T
    v = v0 + v1 * lnw + v2 * lnL + v3 * lnD
    return b0 + b1 * lnN + b2 * lnD + np.exp(c0 + c1 * lnw + c2 * lnL) * (x - v) ** 2


P0 = [3.5, -0.1, -0.1, math.log(0.008), 0.0, 0.0, 0.0, math.log(0.05), 0.0, 0.0]


def fit(rows, y):
    X, y = cols(rows), np.array(y)
    return least_squares(lambda p: loss(p, X) - y, P0,
                         bounds=([0, -3, -3, -12, -3, -3, -3, -10, -3, -3], [10, 3, 3, 2, 3, 3, 3, 3, 3, 3])).x


def predict(params, row):
    return float(loss(params, cols([row]))[0])
