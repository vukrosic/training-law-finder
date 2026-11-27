"""Build the lr-curve data and say whether there are enough sweeps (maintainers only).

    python3 problems/_lr-curve/build.py                       # from data/llm/runs.jsonl.gz (Hugging Face)
    python3 problems/_lr-curve/build.py --table other.jsonl.gz  # preview from a local run table, same columns
    python3 problems/_lr-curve/build.py --min-lrs 4           # count sweeps with 4+ learning rates instead

Rerun it when grid 2 (tlfg2_*, grids/lr-width-depth) is finished and uploaded to the Hugging Face table.
It keeps the rows select() accepts, drops sweeps with fewer than MIN_LRS distinct peak learning rates and
widths with fewer than MIN_GROUP rows, writes data/llm.jsonl.gz, and prints:
  - sweeps per knob value (width, layers, steps, ...) and which knobs have 3+ values to hold out,
  - the noise floor: pooled SD of val_loss over repeated runs of the same setting and learning rate,
  - READY or TOO FEW (fewer than 30 sweeps), and the commands that turn this folder into problems/lr-curve.
"""
import argparse
import collections
import gzip
import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from core.rows import load  # noqa: E402

NEED_SWEEPS = 30
KNOBS = ["width", "layers", "steps", "batch", "seq", "sched", "decay", "warmup", "wd", "min_lr_frac"]


def problem():
    spec = importlib.util.spec_from_file_location("lr_curve_problem", os.path.join(HERE, "problem.py"))
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    return p


def floor(rows):
    """Pooled SD over settings run more than once (same sweep, same peak). Returns (floor, settings, rows)."""
    reps = collections.defaultdict(list)
    for r in rows:
        reps[(r["sweep"], r["peak"])].append(r["val_loss"])
    ss, dof, n_set, n_row = 0.0, 0, 0, 0
    for v in reps.values():
        if len(v) > 1:
            m = sum(v) / len(v)
            ss += sum((x - m) ** 2 for x in v)
            dof += len(v) - 1
            n_set += 1
            n_row += len(v)
    return (math.sqrt(ss / dof) if dof else None), n_set, n_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=os.path.join(ROOT, "data", "llm", "runs.jsonl.gz"))
    ap.add_argument("--min-lrs", type=int, default=None)
    ap.add_argument("--dry", action="store_true", help="count only, write nothing")
    a = ap.parse_args()
    p = problem()
    if a.min_lrs:
        p.MIN_LRS = a.min_lrs
    rows = [p.project(r) for r in load(a.table) if p.select(r)]
    rows = list({(r["tag"], r["machine"]): r for r in rows}.values())   # one row per run and machine
    n_sel = len(rows)
    rows = p.keep(rows)
    n = collections.Counter(p.group(r) for r in rows)
    dropped = sorted(g for g, c in n.items() if c < p.MIN_GROUP)
    rows = [r for r in rows if n[p.group(r)] >= p.MIN_GROUP]
    rows.sort(key=lambda r: (str(r["tag"]), str(r["machine"])))
    sweeps = collections.defaultdict(set)
    for r in rows:
        sweeps[r["sweep"]].add(r["peak"])
    print(f"selected {n_sel} runs; kept {len(rows)} runs in {len(sweeps)} sweeps with {p.MIN_LRS}+ learning rates"
          + (f"; left out widths with under {p.MIN_GROUP} rows: {dropped}" if dropped else ""))
    first = {s: next(r for r in rows if r["sweep"] == s) for s in sweeps}
    holdout = []
    for k in KNOBS:
        c = collections.Counter(first[s][k] for s in sweeps)
        print(f"  sweeps by {k:<11} " + "  ".join(f"{v}:{c[v]}" for v in sorted(c, key=str)))
        if len(c) >= 3:
            holdout.append(k)
    print(f"knobs with 3+ values to hold out: {', '.join(holdout) or 'none'}")
    fl, n_set, n_row = floor(rows)
    if fl is None:
        print("noise floor: no setting was run twice; problem.py keeps the final-loss floor (same trainer and eval set)")
    else:
        print(f"noise floor: {fl:.4f} (pooled SD over {n_set} repeated settings, {n_row} runs)"
              + ("" if n_set >= 10 else "; under 10 settings, so keep the final-loss floor in problem.py"))
    if a.dry:
        return
    out = os.path.join(HERE, "data", "llm.jsonl.gz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + "\n").encode())
    print(f"{os.path.relpath(out, ROOT)}: {len(rows)} rows, {os.path.getsize(out) / 1e6:.2f} MB")
    if len(sweeps) < NEED_SWEEPS:
        print(f"TOO FEW: {len(sweeps)} sweeps, {NEED_SWEEPS} needed. Do not publish; the folder stays problems/_lr-curve.")
        return
    print("READY. Publish with:\n"
          "  git mv problems/_lr-curve problems/lr-curve\n"
          "  for f in problems/lr-curve/formulas/*.py; do python3 core/score.py lr-curve $f --record; done\n"
          "  python3 core/leaderboard.py lr-curve && python3 tools/check.py\n"
          "Run tools/build_problem_data.py's Hugging Face check first if --table was a local file.")


if __name__ == "__main__":
    main()
