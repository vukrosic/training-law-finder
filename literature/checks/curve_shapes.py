"""Which published curve shape fits the readings inside a run? No training, about 20 s, under 300 MB.

    nice -n 10 python3 literature/checks/curve_shapes.py

Reads the 375 frozen runs of problems/forgetting. Every 16th reading after the fact window is one point.
Clock x is either n (steps since the window) or S (sum of the learning rate since the window).
Constants are fitted per width on half of the runs and the error is measured on the other half.
"""
import math
import os
import sys
import zlib
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scipy.optimize import least_squares

from core.rows import problem_rows

SHAPES = {
    "power law, 1/(1+(r x)^q)  [Chang 2406.11813]": lambda p, x: 1 / (1 + (math.exp(p[0]) * x) ** math.exp(p[1])),
    "exponential, exp(-r x)  [moving average, 2405.13698]": lambda p, x: math.exp(-math.exp(p[0]) * x),
    "stretched exponential, exp(-(r x)^q)": lambda p, x: math.exp(-(math.exp(p[0]) * x) ** math.exp(p[1])),
    "Ebbinghaus-style, 1/(1+r ln(1+x/q))": lambda p, x: 1 / (1 + math.exp(p[0]) * math.log1p(x / math.exp(p[1]))),
}


def points(r, clock):
    s, out = 0.0, []
    for i, (lr, k) in enumerate(zip(r["lr"], r["kept"])):
        s += lr
        if i % 16 == 15:
            out.append((s if clock == "S" else i + 1, k))
    return out


def main():
    by_width = defaultdict(list)
    for r in problem_rows("forgetting"):
        if len(r["kept"]) == len(r["lr"]):
            by_width[r["width"]].append(r)
    half = {}
    print(f"{'shape':56s} {'clock':5s} held-out error in points (mean over widths)")
    for name, f in SHAPES.items():
        for clock in ("n", "S"):
            errs = []
            for w, rows in sorted(by_width.items()):
                fit = [p for r in rows if zlib.crc32(r["tag"].encode()) % 2 == 0 for p in points(r, clock)]
                test = [p for r in rows if zlib.crc32(r["tag"].encode()) % 2 == 1 for p in points(r, clock)]
                if not fit or not test:
                    continue
                x0 = [-math.log(sorted(x for x, _ in fit)[len(fit) // 2]), 0.0]
                p = least_squares(lambda p: [f(p, x) - k for x, k in fit], x0).x
                errs.append(100 * math.sqrt(sum((f(p, x) - k) ** 2 for x, k in test) / len(test)))
                if name.startswith("power") and clock == "S":
                    half[w] = (math.exp(-p[0]), math.exp(p[1]), len(rows))
            print(f"{name:56s} {clock:5s} {sum(errs) / len(errs):5.1f}   per width: " + " ".join(f"{e:.1f}" for e in errs))
    print("\npower law on the S clock: S at which half of the fact bits are left, by width")
    for w, (s_half, q, n) in sorted(half.items()):
        print(f"  width {w:5d}  runs {n:3d}  S_half {s_half:7.3f}  q {q:.2f}")


if __name__ == "__main__":
    main()
