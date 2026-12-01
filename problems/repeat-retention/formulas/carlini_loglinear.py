"""Published baseline: memorization grows log-linearly with how many times a sequence is repeated
(Carlini et al. 2022, "Quantifying Memorization Across Neural Language Models", arXiv:2202.07646;
Kandpal et al. 2023, arXiv:2211.08411, the same shape for facts).

    gain_bits = a + b * ln k

k = repeat count (k_rep). Two constants, no model settings and no forgetting after the window.
"""
import math

import numpy as np

CONSTANTS = 2


def fit(rows, y):
    X = np.array([[1.0, math.log(r["k_rep"])] for r in rows])
    return np.linalg.lstsq(X, np.array(y), rcond=None)[0]


def predict(params, row):
    return float(params[0] + params[1] * math.log(row["k_rep"]))
