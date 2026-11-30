"""First looks at three questions of TREE.md, from the run tables. No training, about 30 s, under 1 GB.

    python3 literature/checks/first_looks.py best-lr    # question 5: best learning rate per width and depth
    python3 literature/checks/first_looks.py repeats    # question 3: fact bits against the repeat count
    python3 literature/checks/first_looks.py moe        # question 6: load balance against run length and experts
    python3 literature/checks/first_looks.py recall-fit # question 3: published recall shapes, held-out error
    python3 literature/checks/first_looks.py schedules  # question 4: schedules compared in matched runs

These are plain group means, not held-out scores. They say which way the data points; they are not results.
"""
import collections
import gzip
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from core.rows import OTHER, RUNS, fetch  # noqa: E402


def stream(path):
    with gzip.open(fetch(path), "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def best_lr():
    """One sweep = runs that differ only in the peak learning rate. Best = the peak with the lowest loss."""
    sweeps = collections.defaultdict(dict)
    for r in stream(RUNS):
        if r.get("val_loss") is None or r.get("method") != "dense" or r.get("opt") != "muon" or r.get("peak") != r.get("mlr"):
            continue
        key = tuple(str(r.get(k)) for k in ("width", "layers", "steps", "batch", "seq", "sched", "wd", "min_lr_frac",
                                             "warmup", "protocol", "window", "k"))
        d = sweeps[(r["width"], r["layers"]) + key]
        d[r["peak"]] = min(d.get(r["peak"], 9e9), r["val_loss"])
    best = collections.defaultdict(list)
    n = inside = 0
    for key, d in sweeps.items():
        if len(d) < 4:
            continue
        n += 1
        peaks = sorted(d)
        b = min(d, key=d.get)
        if b not in (peaks[0], peaks[-1]):          # the best value is inside the grid, not at its edge
            inside += 1
            best[key[:2]].append(b)
    print(f"sweeps with 4 or more peaks: {n}; best value inside the grid: {inside}")
    print("width layers sweeps  geometric mean of the best peak")
    xs, ys = [], []
    for (w, L), v in sorted(best.items()):
        g = math.exp(sum(map(math.log, v)) / len(v))
        xs += [math.log(w)] * len(v)
        ys += [math.log(b) for b in v]
        print(f"{w:5d} {L:6d} {len(v):6d}  {g:.4f}")
    slope = np.polyfit(xs, ys, 1)[0]
    print(f"slope of ln(best peak) against ln(width), all sweeps: {slope:.2f}")


def repeats():
    """End-of-run fact bits (lower = better known) against the number of times the fact was shown."""
    by_width = collections.defaultdict(list)
    err = collections.defaultdict(list)
    for r in stream(RUNS):
        if r.get("protocol") != "lf" or r.get("k") != [1, 128] or r.get("F") != 64:
            continue
        ks = sorted(r["bits_by_k"], key=int)
        y = np.array([r["bits_by_k"][k] for k in ks], float)
        x = np.array([int(k) for k in ks], float)
        by_width[r["width"]].append(y)
        for name, f in (("ln k", np.log(x)), ("k", x), ("sqrt k", np.sqrt(x))):
            a = np.c_[np.ones_like(f), f]
            err[name].append(math.sqrt(((y - a @ np.linalg.lstsq(a, y, rcond=None)[0]) ** 2).mean()))
        err["constant"].append(y.std())
    print("mean bits per repeat count (1, 2, 4, ..., 128), by width")
    for w in sorted(by_width):
        if len(by_width[w]) >= 5:
            print(f"{w:5d} runs {len(by_width[w]):4d} ", np.round(np.mean(by_width[w], 0), 1))
    print("mean error of a two-constant fit inside each run, in bits")
    for name, v in err.items():
        print(f"  bits = a + b * {name}: {np.mean(v):.3f}" if name != "constant" else f"  constant: {np.mean(v):.3f}")


def recall_fit():
    """Published shapes for recall against repeats k and model size, fitted on half of the runs.

    Carlini 2202.07646: log-linear in duplicates and in model size. Smith 2605.18732: a sigmoid of the same sum.
    Size is width^2 * layers. Error is in bits on the other half of the runs (chance is about 40 bits).
    """
    import zlib
    from scipy.optimize import least_squares
    fit, test = [], []
    for r in stream(RUNS):
        if r.get("protocol") != "lf" or r.get("k") != [1, 128] or r.get("F") != 64:
            continue
        for k, b in r["bits_by_k"].items():
            row = (math.log(int(k)), math.log(r["width"] ** 2 * r["layers"]) - 12.0, math.log(r["steps"]) - 7.0, b)
            (fit if zlib.crc32(r["tag"].encode()) % 2 == 0 else test).append(row)
    sig = lambda z: 1 / (1 + np.exp(-z))
    shapes = {
        "constant": (lambda p, k, s, t: p[0] + 0 * k, [30.0]),
        "a + b ln k  [Carlini, duplicates]": (lambda p, k, s, t: p[0] + p[1] * k, [30.0, -1.0]),
        "a + b ln k + c ln size  [Carlini, both]": (lambda p, k, s, t: p[0] + p[1] * k + p[2] * s, [30.0, -1.0, -1.0]),
        "B * sigmoid(a + b ln k + c ln size)  [Smith]": (lambda p, k, s, t: p[3] * sig(p[0] + p[1] * k + p[2] * s), [1.0, -0.2, -0.2, 40.0]),
        "a + b ln k + c ln size + d ln k ln size": (lambda p, k, s, t: p[0] + p[1] * k + p[2] * s + p[3] * k * s, [30.0, -1.0, -1.0, 0.0]),
        "a + b ln k + c ln size + d ln k ln size + e ln steps": (lambda p, k, s, t: p[0] + p[1] * k + p[2] * s + p[3] * k * s + p[4] * t, [30.0, -1.0, -1.0, 0.0, 0.0]),
    }
    F, T = np.array(fit), np.array(test)
    print(f"readings: {len(F)} to fit, {len(T)} held out")
    for name, (f, x0) in shapes.items():
        p = least_squares(lambda p: f(p, F[:, 0], F[:, 1], F[:, 2]) - F[:, 3], x0).x
        e = math.sqrt(((f(p, T[:, 0], T[:, 1], T[:, 2]) - T[:, 3]) ** 2).mean())
        print(f"  {name:55s} error {e:.2f} bits   constants {np.round(p, 3)}")


def schedules():
    """Final loss of two schedules in runs where every other setting is the same (the 1,163 frozen runs)."""
    from core.rows import problem_rows
    label = lambda r: "const" if r["sched"] == "const" else f"{r['sched']} to {r['min_lr_frac']:g}" + (f", decay {r['decay']:g}" if r["sched"] == "wsd" else "")
    g = collections.defaultdict(dict)
    for r in problem_rows("final-loss"):
        key = tuple(r[k] for k in ("width", "layers", "heads", "hidden", "batch", "seq", "steps", "peak", "wd", "warmup", "momentum"))
        g[key].setdefault(label(r), []).append(r["val_loss"])
    pairs = collections.defaultdict(list)
    for d in g.values():
        for a in d:
            for b in d:
                if a < b:
                    pairs[(a, b)].append(np.mean(d[a]) - np.mean(d[b]))
    print("schedule A            schedule B            pairs  A lower in  mean loss A - B")
    for (a, b), v in sorted(pairs.items(), key=lambda t: -len(t[1])):
        if len(v) >= 8:
            print(f"{a:21s} {b:21s} {len(v):5d}  {sum(x < 0 for x in v):10d}  {np.mean(v):+.4f}")


def moe():
    """load_cv (spread of tokens over experts; 0 = even) against run length and number of experts."""
    g = collections.defaultdict(list)
    for r in stream(OTHER):
        if r.get("method") == "dense" or r.get("load_cv") is None:
            continue
        c = r.get("config") or {}
        g[("steps", r["steps"])].append(r["load_cv"])
        g[("experts", c.get("n_experts"))].append(r["load_cv"])
        g[("experts per token", c.get("topk"))].append(r["load_cv"])
        g[("balancing", c.get("balance"))].append(r["load_cv"])
    for (name, v), xs in sorted(g.items(), key=lambda t: (t[0][0], str(t[0][1]).zfill(8))):
        if len(xs) >= 20:
            print(f"{name:18s} {str(v):9s} runs {len(xs):6d}  mean load_cv {np.mean(xs):.3f}")
    # same run length and number of experts: the two balancing methods, and what moves with the learning rate
    cell = collections.defaultdict(list)
    for r in stream(OTHER):
        c = r.get("config") or {}
        if r.get("method") != "dense" and r.get("load_cv") is not None and c.get("topk") == 3 and c.get("lr"):
            cell[(r["steps"], c.get("n_experts"), c.get("balance"))].append(
                (r["load_cv"], r.get("maxvio") or 0.0, r.get("zero_expert") or 0.0, math.log(c["lr"]), math.log(c["d_model"])))
    print("steps experts balancing   runs  load_cv  maxvio  unused  corr(load_cv, ln lr)  corr(load_cv, ln width)")
    for (st, ne, bal), xs in sorted(cell.items(), key=lambda t: (t[0][0], t[0][1], str(t[0][2]))):
        if len(xs) < 14 or (bal == "auxfree" and len(xs) < 200 and (st, ne, "quantile") not in cell):
            continue
        a = np.array(xs)
        cr = [np.corrcoef(a[:, 0], a[:, j])[0, 1] if a[:, j].std() > 0 else float("nan") for j in (3, 4)]
        print(f"{st:5d} {ne:7d} {str(bal):9s} {len(xs):6d}  {a[:, 0].mean():7.3f} {a[:, 1].mean():7.3f} {a[:, 2].mean():7.3f}  {cr[0]:20.2f}  {cr[1]:23.2f}")


if __name__ == "__main__":
    {"best-lr": best_lr, "repeats": repeats, "moe": moe, "recall-fit": recall_fit, "schedules": schedules}[sys.argv[1] if len(sys.argv) > 1 else ""]()
