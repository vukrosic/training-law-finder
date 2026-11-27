"""Fill the result tables of PAPER.md from the frozen predictions and the run table, and compute score 2.

    sh gpu.sh pull facts      # in the search folder: refresh the run table first
    python3 drafts/prereg-claims/score.py --results <run table .jsonl> --grids <tlf-setups grids folder>
    python3 drafts/prereg-claims/score.py ... --dry-run --out <copy of PAPER.md to write>

Normal mode scores only the predictions in prereg/grids-2026-11-27.jsonl. That file holds only runs with no
result at the freeze (2026-11-27 17:40 SGT), so every scored run finished after its prediction.

--dry-run tests the pipeline on grid 2 runs that are NOT in the prereg file (they finished before the
freeze). It recomputes their predictions from the frozen constants, uses only sweeps whose 8 runs all
finished before the freeze and depth pairs with both runs finished, and never reads a frozen prediction.
Its numbers are not score 2.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import prereg_grids as pg  # noqa: E402

PREREG = os.path.join(ROOT, "prereg", "grids-2026-11-27.jsonl")
FROZEN = os.path.join(ROOT, "prereg", "frozen-2026-11-27.json")


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / ss if ss > 0 else float("nan")


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def trace(r):
    """Per-reading mean bits after the window and the chance level C."""
    b = [sum(x) / len(x) for x in r["facts_eval"]["gstep"]["bits"]]
    k = r["facts_eval"]["bits_by_k"]
    return b, sum(k[i] for i in ("1", "2", "4")) / 3


def kept(r):
    b, C = trace(r)
    return 1 - (b[-1] - b[0]) / (C - b[0])


def fit_q(r, cfg):
    """q and s0 of kept_t = 1/(1+(S_t/s0)^q); S_t = lr summed over the first t steps after the window."""
    b, C = trace(r)
    S = np.cumsum(pg.lr_after(cfg))
    n = min(len(S), len(b) - 1)
    S, kt = S[:n], np.array([1 - (x - b[0]) / (C - b[0]) for x in b[1:n + 1]])
    f = lambda p: 1 / (1 + (S / math.exp(p[0])) ** p[1]) - kt  # noqa: E731
    s0 = S[int(np.argmin(np.abs(kt - 0.5)))]
    res = least_squares(f, [math.log(s0), 1.0], bounds=([-30, 0.05], [30, 10]))
    return float(res.x[1]), float(math.exp(res.x[0]))


def sweep_stats(v):
    """{peak: val_loss} -> vertex, grid-min index, 2x costs (2 grid steps), curvature."""
    P = sorted(v)
    i = min(range(len(P)), key=lambda j: v[P[j]])
    out = {"vertex": pg.vertex(v), "i": i, "n": len(P)}
    if len(P) == 8 and 2 <= i <= 5:
        out["hi"], out["lo"] = v[P[i + 2]] - v[P[i]], v[P[i - 2]] - v[P[i]]
    s = P[max(0, i - 2): i + 3]
    if 0 < i < len(P) - 1 and len(s) >= 4:
        out["curv"] = float(np.polyfit([math.log(p / P[i]) for p in s], [v[p] for p in s], 2)[0])
    return out


def verdict(dead):
    return "-" if dead is None else ("no" if dead else "yes")


def fmt(x, d=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--grids", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "PAPER.md"))
    a = ap.parse_args()

    jobs = {}
    for p, g in pg.GRIDS.items():
        for line in open(os.path.join(a.grids, g, "a4000.jsonl")):
            j = json.loads(line)
            jobs[j["tag"]] = j
    rows = {}
    for line in open(a.results):
        r = json.loads(line)
        if r["tag"] in jobs and r.get("val_loss") is not None and math.isfinite(r["val_loss"]):
            rows[r["tag"]] = r
    pre = [json.loads(l) for l in open(PREREG)]
    in_pre = {p["tag"] for p in pre} | {t for p in pre for t in p["tag"].split("|")}
    pred = {}

    if a.dry_run:
        fz = json.load(open(FROZEN))
        z2 = pg.load(os.path.join(ROOT, "problems/forgetting/formulas/end_z2.py"))
        la = pg.load(os.path.join(ROOT, "problems/final-loss/formulas/lr_area.py"))
        cl = pg.load(os.path.join(ROOT, "problems/final-loss/formulas/chinchilla_lr.py"))
        use = {t for t in rows if t.startswith("tlfg2") and t not in in_pre}
        rows = {t: rows[t] for t in use}
        for t in use:
            cfg = pg.job_cfg(jobs[t])
            zr = pg.z2_row(cfg, jobs[t]["draw"])
            pred[(t, "C06", "kept", "end_z2")] = z2.kept(fz["end_z2"], zr)
            pred[(t, "C01", "kept", "end_z2_L0")] = z2.kept(fz["end_z2_L0"], zr)
            pred[(t, "C10", "s0", "end_z2_curve")] = math.exp(-float(z2.x(zr) @ np.asarray(fz["end_z2"][:9])))
            pred[(t, "C09", "val_loss", "lr_area")] = la.predict(fz["lr_area"], pg.fl_row(cfg))
            pred[(t, "C09", "val_loss", "chinchilla_lr")] = cl.predict(fz["chinchilla_lr"], pg.fl_row(cfg))
        cells = {}
        for t in use:
            d = jobs[t]["draw"]
            cells.setdefault((d["width"], d["layers"]), []).append(t)
        for (w, L), ts in cells.items():
            if len(ts) < 8:
                continue
            cfg = pg.job_cfg(jobs[ts[0]])
            f = lambda lp: la.predict(fz["lr_area"], pg.fl_row(cfg, math.exp(lp)))  # noqa: E731
            best = minimize_scalar(f, bounds=(math.log(1e-4), 0.0), method="bounded").x
            sid = "tlfg2_w%d_L%d_sweep" % (w, L)
            pred[(sid, "C26", "best_peak", "c26_line")] = math.exp(fz["c26_line"]["ln_a"]) * w ** -0.64
            pred[(sid, "C26", "best_peak", "lr_area_argmin")] = math.exp(best)
            pred[(sid, "C11", "cost_2x_high", "lr_area_bowl")] = f(best + math.log(2)) - f(best)
            pred[(sid, "C11", "cost_2x_low", "lr_area_bowl")] = f(best - math.log(2)) - f(best)
            pred[(sid, "C11", "curvature", "lr_area_bowl")] = (f(best + .05) - 2 * f(best) + f(best - .05)) / .05 ** 2 / 2
    else:
        for p in pre:
            pred[(p["tag"], p["claim"], p["quantity"], p["formula"]) + ((p["k"],) if "k" in p else ())] = p["predicted"]
        keep = {t for t in rows if t in in_pre}
        rows = {t: rows[t] for t in keep}

    T, S2 = {}, []

    def score2(claim, quantity, formula, pairs):
        if len(pairs) >= 3:
            y, p = zip(*pairs)
            S2.append((claim, quantity, formula, len(pairs), r2(y, p), rmse(y, p)))
        else:
            S2.append((claim, quantity, formula, len(pairs), None, None))

    obs = {t: {"kept": kept(r) if (r.get("facts_eval") or {}).get("gstep") else None, "val_loss": r["val_loss"]}
           for t, r in rows.items()}

    # C06 / C01 kept / C10
    for g in ("tlfg2", "tlfg1"):  # table order: grid 2, then grid 1
        pp = [(obs[t]["kept"], pred[(t, "C06", "kept", "end_z2")]) for t in obs
              if t.startswith(g) and (t, "C06", "kept", "end_z2") in pred and obs[t]["kept"] is not None]
        score2("C06", "kept " + g, "end_z2", pp)
        e = rmse(*zip(*pp)) if pp else None
        T.setdefault("C06", []).append(e if e is None else (e, e > 0.05))
    pp = [(obs[t]["kept"], pred[(t, "C01", "kept", "end_z2_L0")]) for t in obs if (t, "C01", "kept", "end_z2_L0") in pred]
    score2("C01", "kept tlfg2", "end_z2_L0", pp)
    qs, s0s = {"tlfg1": {}, "tlfg2": {}}, []
    for t, r in rows.items():
        if t[:5] in qs and (r.get("facts_eval") or {}).get("gstep"):
            q, s0 = fit_q(r, pg.job_cfg(jobs[t]))
            qs[t[:5]].setdefault(jobs[t]["draw"]["width"], []).append(q)
            if (t, "C10", "s0", "end_z2_curve") in pred:
                s0s.append((math.log(s0), math.log(pred[(t, "C10", "s0", "end_z2_curve")])))
    score2("C10", "ln s0", "end_z2_curve", s0s)
    c10 = []
    for g in ("tlfg1", "tlfg2"):
        allq = [q for v in qs[g].values() for q in v]
        m = float(np.median(allq)) if allq else None
        c10.append(m if m is None else (m, not 0.9 <= m <= 1.3))
    wm = {w: float(np.median(v)) for w, v in qs["tlfg1"].items()}
    c10.append((", ".join(f"{w}: {m:.2f}" for w, m in sorted(wm.items())), any(not 0.9 <= m <= 1.3 for m in wm.values()))
               if wm else None)
    T["C10"] = c10
    T["C03"] = [("not tested", None)]

    # C01 depth pairs
    def pairs_of(grid, other, steps):
        cells = {}
        for t in obs:
            if t.startswith(grid):
                d = jobs[t]["draw"]
                cells.setdefault((d["width"], d[other]), {})[d["layers"]] = t
        out = []
        for (w, o), byL in cells.items():
            for L0, L1 in steps:
                if L0 in byL and L1 in byL:
                    out.append((w, L0, byL[L0], byL[L1]))
        return out
    dk = {}
    for w, L0, t0, t1 in pairs_of("tlfg2", "peak", [(2, 4), (4, 8)]):
        if obs[t0]["kept"] is not None and obs[t1]["kept"] is not None:
            dk.setdefault((w, L0), []).append(obs[t1]["kept"] - obs[t0]["kept"])
    worst = max(((abs(float(np.mean(v))), float(np.mean(v)), w, L0) for (w, L0), v in dk.items()), default=None)
    c01 = [None if worst is None else (f"{worst[1]:+.3f} (width {worst[2]}, {worst[3]}→{2 * worst[3]} layers)", worst[0] > 0.01)]
    for grid, other, st in (("tlfg2", "peak", [(2, 4), (4, 8), (8, 12)]), ("tlfg3", "n_facts", [(2, 4), (4, 8), (8, 12)])):
        pr = pairs_of(grid, other, st)
        if pr:
            share = float(np.mean([obs[t1]["val_loss"] < obs[t0]["val_loss"] for _, _, t0, t1 in pr]))
            c01.append((f"{share:.0%} of {len(pr)}", share < 0.9))
        else:
            c01.append(None)
    T["C01"] = c01

    # C09
    pa = [(obs[t]["val_loss"], pred[(t, "C09", "val_loss", "lr_area")]) for t in obs if (t, "C09", "val_loss", "lr_area") in pred]
    pc = [(obs[t]["val_loss"], pred[(t, "C09", "val_loss", "chinchilla_lr")]) for t in obs if (t, "C09", "val_loss", "chinchilla_lr") in pred]
    score2("C09", "val_loss", "lr_area", pa)
    score2("C09", "val_loss", "chinchilla_lr", pc)
    T["C09"] = [(f"{rmse(*zip(*pa)):.4f} against {rmse(*zip(*pc)):.4f}", rmse(*zip(*pa)) >= rmse(*zip(*pc)))] if pa else [None]

    # C26 / C11 from sweeps
    sw = {}
    for t in obs:
        if t.startswith("tlfg2"):
            d = jobs[t]["draw"]
            sw.setdefault((d["width"], d["layers"]), {})[d["peak"]] = obs[t]["val_loss"]
    st = {k: sweep_stats(v) for k, v in sw.items() if len(v) == 8}
    vx = [(w, L, s["vertex"]) for (w, L), s in st.items() if s["vertex"] is not None]
    edge = sum(s["vertex"] is None for s in st.values())
    if len({w for w, _, _ in vx}) >= 2 and len({L for _, L, _ in vx}) >= 2 and len(vx) >= 4:
        A = np.column_stack([np.ones(len(vx)), [math.log(w) for w, _, _ in vx], [math.log(L) for _, L, _ in vx]])
        co = np.linalg.lstsq(A, [math.log(v) for _, _, v in vx], rcond=None)[0]
        a26 = json.load(open(FROZEN))["c26_line"]["ln_a"]
        ratio = math.exp(float(np.median([abs(math.log(v) - (a26 - 0.64 * math.log(w))) for w, _, v in vx])))
        note = f" ({len(vx)} sweeps, {edge} with the minimum at an end)"
        T["C26"] = [(f"{co[1]:+.2f}{note}", not -0.85 <= co[1] <= -0.45), (f"{co[2]:+.2f}", abs(co[2]) > 0.226),
                    (f"{ratio:.2f}", ratio > 1.5)]
    else:
        T["C26"] = [(f"too few sweeps with a vertex ({len(vx)}, {edge} at an end)", None)] + [None, None]
    for fm in ("c26_line", "lr_area_argmin"):
        score2("C26", "ln best peak", fm, [(math.log(s["vertex"]), math.log(pred[("tlfg2_w%d_L%d_sweep" % k, "C26", "best_peak", fm)]))
                                           for k, s in st.items() if s["vertex"] and ("tlfg2_w%d_L%d_sweep" % k, "C26", "best_peak", fm) in pred])
    for qn, key in (("cost_2x_high", "hi"), ("cost_2x_low", "lo"), ("curvature", "curv")):
        score2("C11", qn, "lr_area_bowl", [(s[key], pred[("tlfg2_w%d_L%d_sweep" % k, "C11", qn, "lr_area_bowl")]) for k, s in st.items()
                                           if key in s and ("tlfg2_w%d_L%d_sweep" % k, "C11", qn, "lr_area_bowl") in pred])
    byw = {}
    for (w, L), s in st.items():
        if "hi" in s:
            byw.setdefault(w, []).append((s["hi"], s["lo"]))
    gaps = {w: abs(float(np.median([h for h, _ in v])) - float(np.median([l_ for _, l_ in v]))) for w, v in byw.items()}
    cv = [(w, s["curv"]) for (w, L), s in st.items() if "curv" in s]
    c11 = [None if not gaps else (f"{max(gaps.values()):.4f} (width {max(gaps, key=gaps.get)})", max(gaps.values()) > 0.01)]
    if len({w for w, _ in cv}) >= 2:
        rho = float(spearmanr([w for w, _ in cv], [c for _, c in cv])[0])
        c11.append((f"{rho:+.2f} over {len(cv)} sweeps", rho <= 0))
    else:
        c11.append(None)
    T["C11"] = c11

    # C28 on grid 3
    g3 = [t for t in rows if t.startswith("tlfg3")]
    bits = []
    for t in g3:
        cfg = pg.job_cfg(jobs[t])
        w, L = int(cfg["d_model"]), int(cfg["n_layers"])
        for k in pg.KS:
            y = rows[t]["facts_eval"]["bits_by_k"].get(str(k))
            if y is None:
                continue
            bits.append((w, k, pg.nonemb(w, L), int(cfg["facts"]), float(y), pred.get((t, "C28", "bits", "c28_loglin", k))))
    score2("C28", "bits", "c28_loglin", [(y, p) for *_, y, p in bits if p is not None])
    if len({w for w, *_ in bits}) >= 3:
        X = lambda b, i: [1, math.log2(b[1]), math.log2(b[2]), math.log2(b[3])] + ([math.log2(b[1]) * math.log2(b[2])] if i else [])  # noqa: E731
        th = np.linalg.lstsq(np.array([X(b, 0) for b in bits]), [b[4] for b in bits], rcond=None)[0]
        err = {0: [], 1: []}
        for w0 in {b[0] for b in bits}:
            tr, te = [b for b in bits if b[0] != w0], [b for b in bits if b[0] == w0]
            for i in (0, 1):
                t_ = np.linalg.lstsq(np.array([X(b, i) for b in tr]), [b[4] for b in tr], rcond=None)[0]
                err[i] += [b[4] - float(np.dot(t_, X(b, i))) for b in te]
        e0, e1 = rmse(err[0], np.zeros(len(err[0]))), rmse(err[1], np.zeros(len(err[1])))
        T["C28"] = [(f"{th[1]:+.2f}", not -0.8 <= th[1] <= -0.4), (f"{e1:.2f} with, {e0:.2f} without", e1 < e0)]
    else:
        T["C28"] = [None, None]

    # write the tables
    text = open(os.path.join(HERE, "PAPER.md")).read()
    for c, vals in T.items():
        m = re.search(r"<!-- table:%s -->\n(.*?)<!-- /table:%s -->" % (c, c), text, re.S)
        lines = m.group(1).rstrip("\n").split("\n")
        body = []
        for line, v in zip(lines[2:], vals):
            cells = [x.strip() for x in line.strip("|").split("|")]
            if v is None:
                cells[3], cells[4] = "no runs yet", "-"
            else:
                val, dead = v
                cells[3] = fmt(val, 4) if isinstance(val, float) else str(val)
                cells[4] = verdict(dead) if dead is not None else "-"
            body.append("| " + " | ".join(cells) + " |")
        text = text[:m.start(1)] + "\n".join(lines[:2] + body) + "\n" + text[m.end(1):]
    s2 = "| claim | quantity | formula | runs | R² | RMSE |\n|---|---|---|---|---|---|\n" + "".join(
        f"| {c} | {q} | {f} | {n} | {fmt(r, 3)} | {fmt(e, 4)} |\n" for c, q, f, n, r, e in S2)
    text = re.sub(r"(<!-- table:score2 -->\n).*?(<!-- /table:score2 -->)", lambda m: m.group(1) + s2 + m.group(2), text, flags=re.S)
    if a.dry_run:
        text = "DRY RUN on grid 2 runs that finished before the freeze. Not score 2.\n\n" + text
    open(a.out, "w").write(text)
    print(("DRY RUN: " if a.dry_run else "") + f"{len(rows)} runs scored, tables written to {os.path.basename(a.out)}")
    for c, q, f, n, r, e in S2:
        print(f"  {c:4} {q:22} {f:15} n={n:4} R2={fmt(r, 3):>7} RMSE={fmt(e, 4)}")
    for c, vals in T.items():
        print(f"  {c}: " + "; ".join("-" if v is None else f"{v[0]} -> {verdict(v[1]) if v[1] is not None else '-'}" for v in vals))


if __name__ == "__main__":
    main()
