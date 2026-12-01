"""Published baseline: knowledge is log-linear in how often a fact appears in the training data
(Kandpal et al. 2023, "Large Language Models Struggle to Learn Long-Tail Knowledge", arXiv:2211.08411;
the same shape as Carlini et al. 2022, arXiv:2202.07646, for memorization against duplicate count).

    fact_bits = a + b * ln k

k = how many times the facts were shown (k_rep). Two constants, no model settings.
"""
import math

import numpy as np

CONSTANTS = 2


def fit(rows, y):
    X = np.array([[1.0, math.log(r["k_rep"])] for r in rows])
    return np.linalg.lstsq(X, np.array(y), rcond=None)[0]


def predict(params, row):
    return float(params[0] + params[1] * math.log(row["k_rep"]))
