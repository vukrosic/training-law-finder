"""end_z2 without the depth term: 9 constants (known variant, not on the leaderboard).

Reported in drafts/forgetting-rules/NEXT-STEPS.md, check 3: removing ln(layers/8) from end_z2 changes the
held-out error by 0.3 points or less on every slice. Score 1 is 0.0442 with 9 constants, so under the rule
"0.005 per constant" it ranks above end_z2 (0.0441, 10 constants). tools/novelty_check.py compares every
candidate with it, so finding it again does not count as new.
"""
import math

import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 9
FROZEN = [0.6090888304082575, -0.5929143343302276, 0.8482437722622462, 0.5477102470699494,
          -1.1231337626121998, -0.3217546827755414, 0.17762544026882962,
          0.23118595535279032, 0.24836649590480928]   # theta (8), lnq0


def x(r):
    lp, ld = math.log(r["peak"] / 8e-3), math.log(r["width"] / 256)
    return np.array([1.0, lp, r["wd"], r["min_lr_frac"], math.log(r["steps"] / 1024), ld,
                     lp * ld, ld * ld])


def kept(p, r):
    z = x(r) @ np.asarray(p[:8])
    return 1.0 / (1.0 + math.exp(min(50.0, math.exp(p[8]) * (z + math.log(sum(r["lr"]))))))


def fit(rows, y):
    res = least_squares(lambda p: [kept(p, r) - t for r, t in zip(rows, y)], FROZEN)
    return res.x


def predict(params, row):
    return kept(params, row)
