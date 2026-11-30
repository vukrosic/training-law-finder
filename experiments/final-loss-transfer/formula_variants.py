import os, math, functools, numpy as np
from scipy.optimize import least_squares
FL = set(os.environ.get("FL", "").split(","))
@functools.lru_cache(maxsize=None)
def share(sched, steps, warmup, decay, mlf):
    s = np.arange(steps); lr = np.ones(steps)
    if sched == "wsd":
        d0 = steps - int(round(decay * steps)); m = s >= d0
        lr[m] = 1 - (1 - mlf) * (s[m] - d0 + 1) / (steps - d0)
    elif sched in ("cos", "cosrw"):
        p = (s - warmup) / max(1, steps - warmup); lr = mlf + (1 - mlf) * 0.5 * (1 + np.cos(np.pi * p))
    w = s < warmup; lr[w] = (s[w] + 1) / warmup
    return float(lr.mean())
def endshare(sched, steps, warmup, decay, mlf):
    return mlf if sched in ("cos","wsd","cosrw") else 1.0
def cols(rows):
    return np.array([[math.log(r["nonemb_params"]), math.log(r["tokens"]),
        math.log(r["peak"] * share(r["sched"], r["steps"], r["warmup"], r["decay"], r["min_lr_frac"])),
        r["min_lr_frac"], math.log(r["width"]), math.log(r["batch"]) - math.log(64), math.log(r["seq"]) - math.log(64),
        math.log(r["steps"]), math.log(r["layers"]) - math.log(3), 1.0 if r["sched"]=="const" else 0.0,
        math.log(r["peak"])] for r in rows])
NAMES = ["E","a0","a","b0","b","c","lp","m","k","g","h","aD"]
EXTRA = [x for x in ["qB","qS","kB","kD","qL","cB2","qC","kL","nz","gD","cB1","cS2","dL","aw","gL","mD","cBD","sx"] if x in FL]
DROP = set(os.environ.get("DROP", "").split(","))
_B = dict(zip(["E","a0","a","b0","b","c","lp","m","k","g","h","aD"], zip([2.0, 3.0, 0.3, 3.0, 0.3, 0.05, math.log(0.01), 0.05, 0.0, 0.0, 0.0, 0.0],[0, -20, 0, -20, 0, 0, -12, -2, -3, -1, -3, -1],[10, 40, 3, 40, 3, 5, 2, 2, 3, 1, 3, 1])))
NAMES = [n for n in NAMES if n not in DROP]
CONSTANTS = len(NAMES) + len(EXTRA)
def loss(p, X):
    d = dict(zip(NAMES + EXTRA, p)); g0 = lambda k: d.get(k, 0.0)
    for n in ("m","k","g","h","aD"): d.setdefault(n, 0.0)
    lnN, lnD, lnlam, mlf, lnw, lnB, lnSq, lnS, lnL, cst, lnpk = X.T
    if os.environ.get("PEAK"): lnlam = lnpk
    if "sx" in d: lnlam = lnpk + d["sx"] * (lnlam - lnpk)
    lnDe = lnD + g0("qB") * lnB + g0("qS") * lnSq
    data = np.exp(d["b0"] - d["b"] * (lnDe + d["h"] * (lnlam + 5)) + g0("dL") * lnL)
    size = np.exp(d["a0"] - (d["a"] + d["aD"] * (lnD - 14)) * lnN + g0("qL") * lnL + g0("aw") * (lnw - 5))
    ctr = d["lp"] + d["k"] * (lnw - 5) + g0("kB") * lnB + g0("kD") * (lnD - 15) + g0("kL") * lnL
    bowl = d["c"] * np.exp(d["g"] * (lnN - 13) + g0("gD") * (lnD - 15) + g0("gL") * lnL) * (lnlam - ctr) ** 2
    out = d["E"] + size + data + bowl + d["m"] * mlf * (1 + g0("mD") * (lnD - 15)) + g0("cB2") * lnB ** 2 + g0("qC") * cst + g0("cB1") * lnB + g0("cBD") * lnB ** 2 * (lnD - 15) + g0("cS2") * lnSq ** 2
    if "nz" in d: out = out + d["nz"] * np.exp(lnpk - lnB) * 1e2   # lr/B noise term
    return out
P0 = [_B[n][0] for n in NAMES] + [1.0 if e == "sx" else 0.0 for e in EXTRA]
LO = [_B[n][1] for n in NAMES] + [-3] * len(EXTRA)
HI = [_B[n][2] for n in NAMES] + [3] * len(EXTRA)
def fit(rows, y):
    X, y = cols(rows), np.array(y)
    return least_squares(lambda p: loss(p, X) - y, P0, bounds=(LO, HI)).x
def predict(params, row): return float(loss(params, cols([row]))[0])
