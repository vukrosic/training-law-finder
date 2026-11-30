"""Two standard figures for a formula paper, as PNG under 500 KB each.

    python3 tools/paper_figures.py forgetting drafts/<slug>/formula.py --ref problems/forgetting/formulas/end_z2.py \
        --novelty drafts/<slug>/results/novelty.json --out drafts/<slug>/figures

heldout.png  measured against predicted for every run, each predicted by constants fitted without its model
             width (the score-1 test), new formula next to the reference formula
slices.png   held-out error per slice (from tools/novelty_check.py --out), new formula against the leaderboard
"""
import argparse
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.score import load_module, load_problem, rmse, visible_columns  # noqa: E402


def heldout_points(problem, formula, rows):
    keep = visible_columns(problem)
    data = [({k: v for k, v in r.items() if k in keep}, problem.target(r), problem.group(r)) for r in rows]
    pts = []
    for g in sorted({d[2] for d in data}, key=str):
        train = [d for d in data if d[2] != g]
        params = formula.fit([d[0] for d in train], [d[1] for d in train])
        pts += [(float(formula.predict(params, d[0])), d[1], g) for d in data if d[2] == g]
    return pts


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("formula")
    ap.add_argument("--ref", required=True, help="the leaderboard formula to compare with")
    ap.add_argument("--novelty", help="JSON written by tools/novelty_check.py --out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="new formula")
    a = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("needs matplotlib: pip install matplotlib")
    os.makedirs(a.out, exist_ok=True)
    problem = load_problem(a.problem)
    rows = problem.rows()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharex=True, sharey=True)
    for ax, path, name in ((axes[0], a.ref, os.path.basename(a.ref)[:-3]), (axes[1], a.formula, a.label)):
        pts = heldout_points(problem, load_module(path, "f_" + name.replace(" ", "_")), rows)
        groups = sorted({p[2] for p in pts}, key=lambda v: (isinstance(v, str), v))
        cmap = plt.get_cmap("viridis", len(groups))
        for i, g in enumerate(groups):
            xs = [p[0] for p in pts if p[2] == g]
            ys = [p[1] for p in pts if p[2] == g]
            ax.scatter(xs, ys, s=9, color=cmap(i), label=f"{problem.GROUP_BY} {g}", alpha=0.8, linewidths=0)
        lo = min(min(p[0] for p in pts), min(p[1] for p in pts))
        hi = max(max(p[0] for p in pts), max(p[1] for p in pts))
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.8)
        per = {}
        for g in groups:
            per[g] = rmse([(p[0], p[1]) for p in pts if p[2] == g])
        ax.set_title(f"{name}: score 1 = {sum(per.values()) / len(per):.4f}", fontsize=9)
        ax.set_xlabel("predicted (width held out)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel(f"measured {problem.TARGET}", fontsize=8)
    axes[1].legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "heldout.png"), dpi=200)
    print("wrote " + os.path.join(a.out, "heldout.png"))

    if a.novelty:
        import json
        nov = json.load(open(a.novelty))
        cols = nov["slices"]
        forms = nov["formulas"]
        base = next((f for f in forms if f["path"].endswith("mean.py")), None)
        # leave out the constant and anything no better than it (for example a published bound), so the bars stay readable
        forms = [f for f in forms if f is not base and (base is None or f["slices"]["width" if "width" in cols else cols[0]] < base["slices"]["width" if "width" in cols else cols[0]])]
        def role(f):
            if "role" in f:
                return f["role"]
            # JSON from before novelty_check wrote roles: the drafts/ or work/ files are the candidate, then the ablation
            news = [g for g in forms if g["path"].startswith(("drafts/", "work/"))]
            return "leaderboard" if f not in news else ("candidate" if f is news[0] else "ablation")

        def name(f):
            r = role(f)
            n = f"{f['constants']} constants"
            if r == "candidate":
                return f"{a.label} ({n})"
            if r == "ablation":
                return f"{a.label} without the new part ({n})"
            return f"{os.path.basename(f['path'])[:-3]} ({n})"

        fig, ax = plt.subplots(figsize=(max(7.0, 0.5 * len(cols) + 1.5), 3.2))
        w = 0.8 / len(forms)
        for i, f in enumerate(forms):
            r = role(f)
            ax.bar([j + i * w for j in range(len(cols))], [f["slices"][c] for c in cols], width=w, label=name(f),
                   edgecolor="black" if r == "candidate" else "none", linewidth=0.6)
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(cols))])
        ax.set_xticklabels(["width (score 1)" if c == "width" else c for c in cols], fontsize=7, rotation=35, ha="right")
        ax.set_ylabel("held-out RMSE", fontsize=8)
        ax.axhline(problem.FLOOR, color="0.4", lw=0.8, ls="--", label=f"noise floor {problem.FLOOR}")
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False, ncol=min(3, len(forms) + 1), loc="lower center", bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "slices.png"), dpi=200)
        print("wrote " + os.path.join(a.out, "slices.png"))


if __name__ == "__main__":
    main()
