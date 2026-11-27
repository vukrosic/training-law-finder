"""Prints the two tables in README.md from the forgetting-curve data file. No training.

    python3 drafts/forgetting-curve-shape/curve_map.py <path to problems/forgetting-curve/data/llm.jsonl.gz> [figure.svg]

Table 1: held-out error of ratio_clock.py and two_limits.py when each width, window, weight decay, run length,
schedule, peak learning rate or depth is left out in turn (mean of the per-group RMSE, same rule as core/score.py).
Table 2: the measured forgetting constant ln c by width and peak learning rate (runs with weight decay 0, batch 64).
For one reading, c = (bound / kept - 1) * S_pre / S_now. A run's value is the median over its readings with
kept between 0.1 and 0.9; a cell is the median over its runs.
"""
import collections
import gzip
import json
import math
import os
import sys
import warnings

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ratio_clock  # noqa: E402
import two_limits  # noqa: E402

warnings.filterwarnings("ignore")
FRACS = [1 / 16, 1 / 8, 1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4, 1.0]
rows = []
for i, line in enumerate(gzip.open(sys.argv[1], "rt")):
    r = json.loads(line)
    base = {k: v for k, v in r.items() if not k.startswith("rd_")}
    for j, f in enumerate(FRACS):
        rows.append(dict(base, run=i, frac=f, t_now=r["rd_t"][j], S_now=r["rd_S"][j], kept_now=r["rd_kept"][j]))
y = np.array([r["kept_now"] for r in rows])
print(f"{len(rows) // 8} runs, {len(rows)} rows")
rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))

# Table 1. Both formulas as (residual function on a row mask, list of starts).
Xr, rho, bound = ratio_clock.cols(rows)
d2 = two_limits.cols(rows)
MODELS = {"ratio_clock (5)": (lambda p, m: ratio_clock.kept(p, Xr[m], rho[m], bound[m]), [np.zeros(5)]),
          "two_limits (6)": (lambda p, m: two_limits.kept(p, {k: v[m] for k, v in d2.items()}), two_limits.STARTS)}


def fit(f, starts, m):
    best = None
    for s in starts:
        res = least_squares(lambda p: f(p, m) - y[m], np.array(s, float))
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def held_out(f, starts, key):
    g = np.array([str(r[key]) for r in rows])
    per = [rmse(f(fit(f, starts, g != v), g == v) - y[g == v]) for v in sorted(set(g))]
    return float(np.mean(per)), float(np.max(per))


SLICES = ["width", "window", "wd", "steps", "sched", "peak", "layers"]
print("\nheld-out error (mean of the per-group RMSE; worst group in brackets for width)")
print(f"{'formula':18s}" + "".join(f"{s:>9s}" for s in SLICES) + "  in-sample")
for name, (f, starts) in MODELS.items():
    out = [held_out(f, starts, s) for s in SLICES]
    allm = np.ones(len(rows), bool)
    p = fit(f, starts, allm)
    print(f"{name:18s}" + "".join(f"{m:9.4f}" for m, _ in out) + f"  {rmse(f(p, allm) - y):.4f}   (worst width {out[0][1]:.4f})")
    print("   constants:", np.round(p, 3).tolist())

# Table 2. Measured ln c by width and peak learning rate.
per_run = collections.defaultdict(list)
for r, rh, b in zip(rows, rho, bound):
    if r["wd"] == 0 and r["batch"] == 64 and 0.1 < r["kept_now"] < 0.9 and r["kept_now"] < b:
        per_run[(r["run"], r["width"], r["peak"])].append(math.log(b / r["kept_now"] - 1) - rh)
cell = collections.defaultdict(list)
for (_, w, pk), v in per_run.items():
    cell[(w, pk)].append(float(np.median(v)))
peaks = [0.004, 0.008, 0.016, 0.032]   # the four peaks with enough runs for a column
print("\nmeasured ln c, weight decay 0, batch 64 (median over runs; cells with at least 3 runs; number of runs in brackets)")
print(f"{'width':>6s}" + "".join(f"{pk:>12g}" for pk in peaks))
for w in sorted({w for w, _ in cell}):
    line = f"{w:6d}"
    for pk in peaks:
        v = cell.get((w, pk), [])
        line += f"{np.median(v):7.2f} ({len(v):2d})" if len(v) >= 3 else f"{'':12s}"
    print(line)

# Optional figure: second argument = path of the SVG to write.
if len(sys.argv) > 2:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blues = {0.004: "#9ecae1", 0.008: "#4292c6", 0.016: "#08519c"}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ws = np.array([24, 2048])
    pfit = fit(*MODELS["two_limits (6)"], np.ones(len(rows), bool))
    ax.plot(ws, pfit[0] + pfit[1] * np.log(ws / 256), color="#888888", lw=1, ls="--", zorder=1)
    ax.text(30, pfit[0] + pfit[1] * math.log(30 / 256) + 0.12, "width limit, slope %.2f" % pfit[1], color="#555555", fontsize=8)
    for pk, col in blues.items():
        pts = [(w, float(np.median(v))) for (w, q), v in sorted(cell.items()) if q == pk and len(v) >= 3]
        ax.plot([a for a, _ in pts], [b for _, b in pts], color=col, lw=2, marker="o", ms=5, label=f"peak {pk:g}")
        ax.text(pts[-1][0] * 1.08, pts[-1][1], f"{pk:g}", color="#333333", fontsize=8, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128, 256, 512, 1024, 2048])
    ax.set_xticklabels(["32", "64", "128", "256", "512", "1024", "2048"])
    ax.set_xlabel("width")
    ax.set_ylabel("measured ln c (higher = faster forgetting)")
    ax.set_title("Narrow models: width sets the rate. Wide models: learning rate sets it.", fontsize=10, loc="left")
    ax.grid(color="#e5e5e5", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, title="peak learning rate", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(sys.argv[2])
