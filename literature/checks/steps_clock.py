"""Chang et al. 2024 shape with steps as the clock: kept = 1 / (1 + (r * n)^q), n = steps after the facts."""
import math
from scipy.optimize import least_squares
CONSTANTS = 2
def kept(p, r):
    return 1.0 / (1.0 + math.exp(min(50.0, math.exp(p[1]) * (p[0] + math.log(len(r["lr"]))))))
def fit(rows, y):
    return least_squares(lambda p: [kept(p, r) - t for r, t in zip(rows, y)], [-6.0, 0.0]).x
def predict(params, row):
    return kept(params, row)
