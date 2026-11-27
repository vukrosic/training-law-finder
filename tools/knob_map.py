"""How does the target change with one knob? The measured map, the formula's fit, and where it breaks.

    python3 tools/knob_map.py forgetting wd --formula problems/forgetting/formulas/end_z2.py \
        --out drafts/<slug>/results/knob_map.json --plot drafts/<slug>/figures/knob_map.png

Prints two tables, every number ready for CLAIMS.md (cite this command):

1. Per value of the knob: runs, mean measured target, mean predicted target, held-out RMSE. Predictions
   are held out by model width (the score-1 folds), so a large RMSE at one value shows where the formula breaks.
   "knob held out" is the RMSE when that knob value is left out of the fit (blank for groups under 5 rows
   or over 2/3 of the rows, as in tools/novelty_check.py).
2. Matched pairs: runs that are equal in every setting except the knob (and the columns fixed by it, for
   example fwlo and fwhi for window). For each value against the base value: the number of pairs, the mean
   measured change, the mean predicted change, and in how many pairs the formula gets the sign right.
   This is the cleanest answer to "how does the target change with the knob, all else equal".
"""
import argparse
import json
import math
import os
import sys
import warnings
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.score import load_module, load_problem, rmse, visible_columns  # noqa: E402

MIN_ROWS = 5
MAX_SHARE = 2 / 3


def order(v):
    return (isinstance(v, str), v if not isinstance(v, str) else str(v))


def fmt(v):
    return "" if v is None else f"{v:+.4f}" if isinstance(v, float) and v < 0 else f"{v:.4f}" if isinstance(v, float) else str(v)


def predict_out(problem, formula, data, key, skip_big):
    """Prediction for every row with constants fitted without the rows that share its `key` value."""
    pred = [None] * len(data)
    sizes = Counter(key(d) for d in data)
    for g in sizes:
        if sizes[g] < MIN_ROWS or (skip_big and sizes[g] > MAX_SHARE * len(data)):
            continue
        train = [d for d in data if key(d) != g]
        params = formula.fit([d[0] for d in train], [d[1] for d in train])
        for i, d in enumerate(data):
            if key(d) == g:
                pred[i] = float(formula.predict(params, d[0]))
    return pred


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("knob", help="a setting column, for example wd, window, min_lr_frac, peak, steps, width")
    ap.add_argument("--formula", required=True, help="the formula whose fit is shown (the best leaderboard one, or yours)")
    ap.add_argument("--base", help="the value the pairs compare against (default: the most common value)")
    ap.add_argument("--ignore", default="", help="comma-separated columns not held equal in the pairs: columns read off at "
                    "each reading or computed from the knob (for example t_now,S_now,lr_now,n_after,S_end on forgetting-curve)")
    ap.add_argument("--out", help="write the numbers as JSON here")
    ap.add_argument("--plot", help="write a PNG of the map here (needs matplotlib)")
    a = ap.parse_args()

    problem = load_problem(a.problem)
    formula = load_module(a.formula, "formula")
    rows = problem.rows()
    keep = visible_columns(problem)
    if a.knob not in keep:
        raise SystemExit(f"{a.knob} is not a setting column of {a.problem}; choose one of: {', '.join(sorted(keep))}")
    data = [({k: v for k, v in r.items() if k in keep}, problem.target(r)) for r in rows]
    gb = problem.GROUP_BY

    def width_key(d):
        return d[0][gb]

    def knob_key(d):
        return d[0][a.knob]

    pw = predict_out(problem, formula, data, width_key, False)
    pk = predict_out(problem, formula, data, knob_key, True)
    values = sorted({knob_key(d) for d in data}, key=order)

    per = []
    for v in values:
        idx = [i for i, d in enumerate(data) if knob_key(d) == v]
        both = [i for i in idx if pw[i] is not None]
        kh = [i for i in idx if pk[i] is not None]
        per.append({"value": v, "runs": len(idx),
                    "measured": sum(data[i][1] for i in idx) / len(idx),
                    "predicted": sum(pw[i] for i in both) / len(both) if both else None,
                    "rmse": rmse([(pw[i], data[i][1]) for i in both]) if both else None,
                    "rmse_knob_out": rmse([(pk[i], data[i][1]) for i in kh]) if kh else None})

    # columns fixed by the knob (one value per knob value) are not held equal in the pairs
    scal = [k for k in keep if k != a.knob and all(not isinstance(d[0].get(k), (list, dict)) for d in data)]
    tied = [k for k in scal if all(len({str(d[0].get(k)) for d in data if knob_key(d) == v}) == 1 for v in values)
            and len({str(d[0].get(k)) for d in data}) > 1]
    ignore = {c.strip() for c in a.ignore.split(",") if c.strip()}
    bad = sorted(ignore - set(keep))
    if bad:
        raise SystemExit(f"--ignore: {', '.join(bad)} not setting columns of {a.problem}")
    match = [k for k in scal if k not in tied and k not in ignore]
    base = a.base if a.base is not None else Counter(knob_key(d) for d in data).most_common(1)[0][0]
    if a.base is not None:
        base = next((v for v in values if str(v) == a.base), None)
        if base is None:
            raise SystemExit(f"--base {a.base} is not a value of {a.knob}: {', '.join(map(str, values))}")
    groups = defaultdict(list)
    for i, d in enumerate(data):
        groups[tuple(str(d[0].get(k)) for k in match)].append(i)
    pairs = defaultdict(list)
    for idx in groups.values():
        bases = [i for i in idx if knob_key(data[i]) == base]
        for j in idx:
            if knob_key(data[j]) == base:
                continue
            for i in bases:
                if pw[i] is None or pw[j] is None:
                    continue
                pairs[knob_key(data[j])].append((data[j][1] - data[i][1], pw[j] - pw[i]))
    pair_rows = []
    for v in values:
        if v == base or not pairs[v]:
            continue
        ps = pairs[v]
        pair_rows.append({"value": v, "pairs": len(ps), "measured_change": sum(p[0] for p in ps) / len(ps),
                          "predicted_change": sum(p[1] for p in ps) / len(ps),
                          "sign_right": sum(1 for m, p in ps if (m > 0) == (p > 0)), "change_rmse": rmse(ps)})

    T = getattr(problem, "TARGET", "target")
    out = [f"Knob map: {a.problem}, {T} against {a.knob}, {len(rows)} runs, formula {os.path.relpath(os.path.abspath(a.formula), ROOT)}",
           f"Predictions held out by {gb} (score-1 folds). Floor {problem.FLOOR}.", "",
           f"| {a.knob} | runs | mean measured {T} | mean predicted | held-out RMSE | RMSE, {a.knob} held out |",
           "|---|---|---|---|---|---|"]
    out += [f"| {r['value']} | {r['runs']} | {fmt(r['measured'])} | {fmt(r['predicted'])} | {fmt(r['rmse'])} | {fmt(r['rmse_knob_out'])} |" for r in per]
    worst = max((r for r in per if r["rmse"] is not None), key=lambda r: r["rmse"])
    out += ["", f"Where it breaks: largest held-out RMSE at {a.knob}={worst['value']} ({worst['rmse']:.4f}, {worst['runs']} runs).", ""]
    shown = [k for k in match if len({str(d[0].get(k)) for d in data}) > 1]   # leave out columns that never vary
    out += [f"Matched pairs against {a.knob}={base}: equal in {', '.join(shown)}" + (f"; {', '.join(tied)} move with {a.knob}" if tied else "") + ".",
            f"| {a.knob} | pairs | mean measured change | mean predicted change | sign right | RMSE of the change |",
            "|---|---|---|---|---|---|"]
    out += [f"| {r['value']} | {r['pairs']} | {fmt(r['measured_change'])} | {fmt(r['predicted_change'])} | {r['sign_right']} of {r['pairs']} | {fmt(r['change_rmse'])} |" for r in pair_rows]
    if not pair_rows:
        out.append("(no matched pairs: no two runs differ only in this knob. If the rows hold several readings per run, "
                   "columns read off at each reading or computed from the knob differ in every pair: rerun with "
                   "--ignore <those columns> and keep a position column such as frac)")
    print("\n".join(out))

    res = {"problem": a.problem, "knob": a.knob, "formula": a.formula, "base": base, "matched_on": match,
           "moves_with_knob": tied, "per_value": per, "pairs": pair_rows}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=str)
    if a.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            raise SystemExit("--plot needs matplotlib: pip install matplotlib")
        os.makedirs(os.path.dirname(os.path.abspath(a.plot)), exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
        xs = list(range(len(per)))
        axes[0].plot(xs, [r["measured"] for r in per], "o-", label="measured")
        axes[0].plot(xs, [r["predicted"] if r["predicted"] is not None else math.nan for r in per], "s--", label="predicted (width held out)")
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels([str(r["value"]) for r in per], fontsize=7)
        axes[0].set_xlabel(a.knob, fontsize=8)
        axes[0].set_ylabel(f"mean {T}", fontsize=8)
        axes[0].legend(fontsize=6, frameon=False)
        axes[1].bar(xs, [r["rmse"] or 0 for r in per])
        axes[1].axhline(problem.FLOOR, color="0.4", lw=0.8, ls="--")
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels([str(r["value"]) for r in per], fontsize=7)
        axes[1].set_xlabel(a.knob, fontsize=8)
        axes[1].set_ylabel("held-out RMSE", fontsize=8)
        for ax in axes:
            ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=200)
        print("wrote " + a.plot)


if __name__ == "__main__":
    main()
