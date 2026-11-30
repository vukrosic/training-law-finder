"""Scores the predictions written by grid4_predict.py once the runs have results. No training.

    python3 drafts/forgetting-curve-shape/grid4_score.py drafts/forgetting-curve-shape/results/grid4_predictions.json <results .jsonl or .jsonl.gz> [more result files]

A result line needs "tag" and "kept" (the share of facts kept at every step after the fact window, as in
data/llm/runs.jsonl.gz). The measured value at a reading is the mean of the 5 steps around it, the same
smoothing as problems/forgetting-curve/problem.py. Prints, per formula, the RMSE per width (and its mean, the
analogue of score 1), per peak learning rate and per schedule. A run with no result yet is listed as missing.
"""
import collections
import gzip
import json
import math
import sys

pred = {r["tag"]: r for r in json.load(open(sys.argv[1]))["runs"]}
names = list(next(iter(pred.values()))["pred"])

err = collections.defaultdict(list)      # (formula, key, value) -> squared errors
scored, bad = set(), []
for path in sys.argv[2:]:
    for line in (gzip.open(path, "rt") if path.endswith(".gz") else open(path)):
        r = json.loads(line)
        p, kept = pred.get(r.get("tag")), r.get("kept")
        if p is None or not kept:
            continue
        if len(kept) != p["n_after"]:
            bad.append((r["tag"], len(kept)))
            continue
        scored.add(r["tag"])
        for j, t in enumerate(p["t"]):
            seg = kept[max(0, t - 2):t + 3]
            y = sum(seg) / len(seg)
            for n in names:
                e = (p["pred"][n][j] - y) ** 2
                for key in ("width", "peak", "sched"):
                    err[(n, key, p[key])].append(e)
                err[(n, "all", "all")].append(e)

rmse = lambda v: math.sqrt(sum(v) / len(v))
print(f"scored {len(scored)} of {len(pred)} runs; missing: {sorted(set(pred) - scored) or 'none'}")
if bad:
    print("skipped, kept has the wrong length:", bad)
if not scored:
    sys.exit()
for key in ("width", "peak", "sched"):
    vals = sorted({k[2] for k in err if k[1] == key}, key=lambda v: (isinstance(v, str), v))
    print(f"\nRMSE by {key}\n{'formula':14s}" + "".join(f"{str(v):>9s}" for v in vals) + "     mean   pooled")
    for n in names:
        per = [rmse(err[(n, key, v)]) for v in vals]
        print(f"{n:14s}" + "".join(f"{x:9.4f}" for x in per) + f"{sum(per) / len(per):9.4f}{rmse(err[(n, 'all', 'all')]):9.4f}")
