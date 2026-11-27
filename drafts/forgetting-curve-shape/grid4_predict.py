"""Writes predictions for the runs of a grid before their results exist. No training.

    python3 drafts/forgetting-curve-shape/grid4_predict.py <problem data .jsonl.gz> <grid job file .jsonl> <out .json> formula.py [formula.py ...]

Each formula is fitted once on every row of the problem data file (8 readings per run) and then predicts the
share of facts kept for each job in the grid file, at about 24 readings after the fact window: the 8 readings the
problem scores (1/16 ... all of the steps after the window) and one every 32 steps. A job's settings come from
its "args" list (the training command), so nothing measured is read. The output is one JSON file: the fitted
constants and one entry per run.
"""
import gzip
import importlib.util
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ratio_clock import share_sum  # noqa: E402

FRACS = [1 / 16, 1 / 8, 1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4, 1.0]
data_path, grid_path, out_path, formula_paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]

# Training rows: the same expansion as problems/forgetting-curve/problem.py.
train, y = [], []
for line in gzip.open(data_path, "rt"):
    r = json.loads(line)
    base = {k: v for k, v in r.items() if not k.startswith("rd_") and k != "tag"}
    for j, f in enumerate(FRACS):
        train.append(dict(base, frac=f, t_now=r["rd_t"][j], S_now=r["rd_S"][j], lr_now=r["rd_lr"][j]))
        y.append(r["rd_kept"][j])


def load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


formulas = {os.path.basename(p)[:-3]: load(p) for p in formula_paths}
params = {name: f.fit(train, y) for name, f in formulas.items()}


def settings(job):
    a = job["args"]
    s = dict(x.split("=", 1) for x in a if "=" in x)
    steps = int(a[a.index("--steps") + 1])
    fwlo, fwhi = float(s["fwlo"]), float(s["fwhi"])
    w1 = max(int(fwlo * steps) + 1, int(fwhi * steps))     # last step of the fact window, as in the training code
    return {"width": int(s["d_model"]), "layers": int(s["n_layers"]), "heads": int(s["n_heads"]),
            "hidden": int(s["dense_hidden"]), "batch": int(s["batch"]), "seq": int(s["seq_len"]), "steps": steps,
            "sched": s["sched"], "peak": float(s["lr"]), "mlr": float(s["mlr"]), "wd": float(s["mwd"]),
            "min_lr_frac": float(s["min_lr_frac"]), "warmup": int(s["warmup"]), "decay": float(s["decay"]),
            "momentum": 0.95, "window": "A" if fwhi == 0.45 else "B", "fwlo": fwlo, "fwhi": fwhi,
            "params": job["draw"]["params"], "tokens": job["draw"]["tokens"], "n_after": steps - w1}


doc = {"constants": {k: [round(float(v), 6) for v in p] for k, p in params.items()}, "fitted_on_rows": len(train), "runs": []}
seen = set()
for line in open(grid_path):
    job = json.loads(line)
    if job["tag"] in seen:
        continue
    seen.add(job["tag"])
    s = settings(job)
    n, w1 = s["n_after"], s["steps"] - s["n_after"]
    cs = share_sum(s["sched"], s["steps"], s["warmup"], s["decay"], s["min_lr_frac"]) * s["peak"]
    lr = np.diff(np.concatenate([[0.0], cs]))[w1:]
    S = np.cumsum(lr)
    idx = sorted({max(1, round(f * (n - 1))) for f in FRACS} | set(range(32, n, 32)))
    rows = [dict(s, S_end=float(S[-1]), frac=i / (n - 1), t_now=i, S_now=float(S[i]), lr_now=float(lr[i])) for i in idx]
    pred = {name: [round(float(f.predict(params[name], r)), 4) for r in rows] for name, f in formulas.items()}
    keep = {k: s[k] for k in ("width", "layers", "peak", "sched", "steps", "n_after")}
    doc["runs"].append(dict(tag=job["tag"], **keep, t=idx, S=[round(float(S[i]), 6) for i in idx], pred=pred))
with open(out_path, "w") as out:
    out.write("{\n" + ",\n".join(f' "{k}": {json.dumps(v)}' for k, v in doc.items() if k != "runs")
              + ',\n "runs": [\n  ' + ",\n  ".join(json.dumps(r) for r in doc["runs"]) + "\n ]\n}\n")
print(f"{len(seen)} runs, {len(formulas)} formulas, fitted on {len(train)} rows -> {out_path}")
