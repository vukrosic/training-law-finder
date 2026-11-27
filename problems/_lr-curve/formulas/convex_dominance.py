"""The published loss-vs-learning-rate form of Bu et al. 2026 (arXiv 2602.07145), with size laws for its terms.

Bu et al. bound the last-iterate loss of a run with peak learning rate eta and T steps by
    L(eta, T) = L* + q1^2 / (T * eta) + eta * q2^2
(their Eq. 2.5): too small a rate leaves distance to cover (q1^2 / (T eta)), too large a rate adds noise
(eta q2^2). They fit q1, q2 per setting. Here they follow power laws in model size so the curve can be
predicted at a width the fit never saw:
    L* = E + exp(a0 - a * (ln N - 13)),  q1 = exp(p0 + p1 * (ln N - 13)),  q2 = exp(r0 + r1 * (ln N - 13))
N = non-embedding parameters, T = steps. 7 constants.
"""
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 7


def cols(rows):
    return np.array([[r["peak"], r["steps"], math.log(r["nonemb_params"]) - 13] for r in rows])


def loss(p, X):
    E, a0, a, p0, p1, r0, r1 = p
    eta, T, lnN = X.T
    q1, q2 = np.exp(p0 + p1 * lnN), np.exp(r0 + r1 * lnN)
    return E + np.exp(a0 - a * lnN) + q1 ** 2 / (T * eta) + eta * q2 ** 2


P0 = [2.5, 0.0, 0.3, -1.0, 0.0, 1.0, 0.0]


def fit(rows, y):
    X, y = cols(rows), np.array(y)
    return least_squares(lambda p: loss(p, X) - y, P0,
                         bounds=([0, -20, -3, -10, -3, -10, -3], [10, 20, 3, 10, 3, 10, 3])).x


def predict(params, row):
    return float(loss(params, cols([row]))[0])
