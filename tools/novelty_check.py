"""Novelty gates for a formula paper. Scores a candidate against every leaderboard formula and prints
which gates of agents/novelty.md it passes, as a block to paste into the paper folder's NOVELTY.md.

    python3 tools/novelty_check.py forgetting work/paper-run/formulas/best.py --ablation work/paper-run/formulas/no_new_part.py
    python3 tools/novelty_check.py forgetting best.py --ablation base.py --out drafts/<slug>/results/novelty.json

"Leaderboard" here means every formula in problems/<name>/scores.jsonl plus the known variants in
problems/<name>/known/ (already reported, not recorded).

Exit code 0 when gate 1 (A, B or C) and gates 2-3 pass, 1 otherwise. Gates 4-6 (literature, claims,
limits) are checked by the agent and by tools/verify_claims.py; see agents/novelty.md.

Slices: score 1 holds out one model width at a time. The same is done here for every setting column
with 2 to 12 values that hold 5 or more rows each (layers, steps, peak learning rate, weight decay, ...).
Rows in smaller groups stay in every training fold and are never held out. Off the score-1 column, a
group with more than 2/3 of the rows is not held out either (the rest is too few rows to fit on), so a
slice asks: fitted on the common values, how well does the formula predict the rare ones?

Ranked score = score 1 + 0.005 * constants. It is the rule of problems/README.md ("each added constant
must lower score 1 by at least 0.005") written as one number: the lower ranked score takes the top spot.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import warnings
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.score import load_module, load_problem, rmse, visible_columns  # noqa: E402

PER_CONSTANT = 0.005   # problems/README.md rule 2
MARGIN_A = 0.002       # gate A: ranked score must be lower than the best leaderboard ranked score by this much
SLICE_GAIN = 0.01      # gate B: smallest drop in held-out error on one slice that counts
SLICE_REL = 0.15       # gate B: and at least this share of that slice's best leaderboard error
SLICE_HURT = 0.01      # gate B: no other slice may get worse than the reference by more than this
MIN_ROWS = 5
MAX_SHARE = 2 / 3
WEAK_MARGIN = 0.002    # a pass by less than this past its threshold is reported as weak


def slice_columns(problem, rows):
    import yaml
    cols = yaml.safe_load(open(os.path.join(ROOT, "core", "columns.yaml")))
    out = [problem.GROUP_BY]
    def partition(vals):   # group labels, with rows of small groups blanked (they are never held out)
        c = Counter(vals)
        return tuple(v if c[v] >= MIN_ROWS else "" for v in vals)
    seen = {partition([str(r.get(problem.GROUP_BY)) for r in rows])}
    for k, v in cols.items():
        if v["kind"] not in ("setting", "id") or k in out or k in ("tag", "file", "family", "machine", "device"):
            continue
        vals = [r.get(k) for r in rows if not isinstance(r.get(k), (list, dict)) and r.get(k) is not None]
        if len(vals) < len(rows):
            continue
        c = Counter(map(str, vals))
        big = [g for g, n in c.items() if n >= MIN_ROWS]
        part = partition(list(map(str, vals)))
        same = any(len({(x, y) for x, y in zip(part, q) if x and y}) == len({x for x in part if x}) == len({y for y in q if y})
                   for q in seen)
        if 2 <= len(c) <= 12 and len(big) >= 2 and not same:   # skip a column that splits the rows like an earlier one
            out.append(k)
            seen.add(part)
    return out


def held_out(problem, formula, rows, col):
    """Mean held-out RMSE over the groups of `col` with MIN_ROWS or more rows. On slices other than score 1's
    own column, a group with more than MAX_SHARE of the rows is not held out: the rest is too small to fit on."""
    keep = visible_columns(problem)
    data = [({k: v for k, v in r.items() if k in keep}, problem.target(r), str(r.get(col))) for r in rows]
    sizes = Counter(d[2] for d in data)
    per = {}
    for g in sorted(sizes):
        if sizes[g] < MIN_ROWS or (col != problem.GROUP_BY and sizes[g] > MAX_SHARE * len(data)):
            continue
        train = [d for d in data if d[2] != g]
        params = formula.fit([d[0] for d in train], [d[1] for d in train])
        per[g] = rmse([(float(formula.predict(params, d[0])), d[1]) for d in data if d[2] == g])
    return sum(per.values()) / len(per), per


def in_sample_predictions(problem, formula, rows):
    keep = visible_columns(problem)
    X = [{k: v for k, v in r.items() if k in keep} for r in rows]
    y = [problem.target(r) for r in rows]
    params = formula.fit(X, y)
    return [float(formula.predict(params, x)) for x in X]


def leaderboard_formulas(name):
    path = os.path.join(ROOT, "problems", name, "scores.jsonl")
    seen, out = set(), []
    for line in open(path):
        rec = json.loads(line)
        if rec.get("family", "all") != "all" or rec.get("measured") or rec["formula"] in seen:
            continue
        seen.add(rec["formula"])
        out.append(os.path.join(ROOT, rec["formula"]))
    known = os.path.join(ROOT, "problems", name, "known")   # reported variants that are not on the leaderboard
    if os.path.isdir(known):
        out += sorted(os.path.join(known, f) for f in os.listdir(known) if f.endswith(".py"))
    return out


def rel(path):
    r = os.path.relpath(path, ROOT)
    return path if r.startswith("..") else r


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def profile(problem, path, rows, cols, cache):
    key = f"v2|{sha(path)}|{len(rows)}|{','.join(cols)}"
    if key in cache:
        return dict(cache[key], path=rel(path))
    f = load_module(path, "f_" + sha(path))
    res = {"path": rel(path), "constants": getattr(f, "CONSTANTS", None), "slices": {}, "groups": {}}
    for c in cols:
        m, per = held_out(problem, f, rows, c)
        res["slices"][c] = round(m, 5)
        res["groups"][c] = sorted(per)
    res["pred"] = [round(p, 5) for p in in_sample_predictions(problem, f, rows)]
    cache[key] = res
    return dict(res)


def ranked(p, col):
    return p["slices"][col] + PER_CONSTANT * (p["constants"] or 0)


def main():
    warnings.filterwarnings("ignore")   # overflow warnings from formulas' fits during held-out folds
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("formula")
    ap.add_argument("--ablation", help="the candidate with its new part removed (gate 3)")
    ap.add_argument("--out", help="write the numbers as JSON here")
    ap.add_argument("--cache", default=os.path.join(ROOT, "work", ".novelty_cache.json"))
    a = ap.parse_args()

    problem = load_problem(a.problem)
    rows = problem.rows()
    cols = slice_columns(problem, rows)
    g = problem.GROUP_BY
    try:
        cache = json.load(open(a.cache))
    except (OSError, ValueError):
        cache = {}

    board = [profile(problem, p, rows, cols, cache) for p in leaderboard_formulas(a.problem)]
    cand = profile(problem, os.path.abspath(a.formula), rows, cols, cache)
    abl = profile(problem, os.path.abspath(a.ablation), rows, cols, cache) if a.ablation else None
    os.makedirs(os.path.dirname(a.cache), exist_ok=True)
    json.dump(cache, open(a.cache, "w"))

    ref = min(board, key=lambda p: ranked(p, g))   # the leaderboard's reference formula under the constants rule
    k = cand["constants"] or 0
    lines = [f"Novelty check: {a.problem}, {len(rows)} rows, candidate {cand['path']} ({k} constants)",
             f"Reference formula (lowest ranked score = score 1 + {PER_CONSTANT} x constants): {ref['path']}", ""]
    hdr = "| formula | constants | ranked | " + " | ".join(("score 1 (" + c + ")") if c == g else c for c in cols) + " |"
    lines += [hdr, "|" + "---|" * (len(cols) + 3)]
    for p in board + [cand] + ([abl] if abl else []):
        tag = " (candidate)" if p is cand else " (ablation)" if p is abl else ""
        lines.append(f"| {p['path']}{tag} | {p['constants']} | {ranked(p, g):.4f} | " +
                     " | ".join(f"{p['slices'][c]:.4f}" for c in cols) + " |")
    lines.append("")

    # gate 1A: better under the constants rule on score 1

    # gate 1B: fixes one slice the leaderboard fails on, without hurting the others
    # a slice with one held-out group is one test, not a pattern: it is shown but cannot pass gate 1B
    wins, single = [], []
    for c in cols:
        if c == g:
            continue
        best = min(board, key=lambda p: p["slices"][c])
        need = max(SLICE_GAIN, SLICE_REL * best["slices"][c], PER_CONSTANT * max(0, k - (best["constants"] or 0)))
        if best["slices"][c] - cand["slices"][c] >= need:
            if len(cand["groups"][c]) < 2:
                single.append((c, cand["groups"][c]))
            else:
                wins.append((c, best, need))
    hurt = [c for c in cols if cand["slices"][c] - ref["slices"][c] > (SLICE_HURT if c != g else PER_CONSTANT)]
    hurt_off = [c for c in hurt if c != g]

    # gate 1A: better under the constants rule on score 1, and no other slice much worse (a win found by trying
    # many candidates on the width folds alone must also hold when other settings are held out)
    gate_a = ranked(cand, g) <= ranked(ref, g) - MARGIN_A and not hurt_off
    lines.append(f"Gate 1A (beats the leaderboard on score 1 under the constants rule, no slice worse by > {SLICE_HURT}): "
                 f"{'PASS' if gate_a else 'fail'}. Ranked score {ranked(cand, g):.4f} vs reference {ranked(ref, g):.4f} "
                 f"(needs <= {ranked(ref, g) - MARGIN_A:.4f})." + (f" Worse on: {', '.join(hurt_off)}." if hurt_off else ""))
    gate_b = bool(wins) and not hurt
    if wins:
        for c, best, need in wins:
            lines.append(f"  slice {c}: {cand['slices'][c]:.4f} vs best leaderboard {best['slices'][c]:.4f} ({best['path']}), needed a drop of {need:.4f}")
    for c, gs in single:
        lines.append(f"  slice {c} improves enough, but only one group ({', '.join(gs)}) is held out on it, so it cannot pass gate 1B")
    lines.append(f"Gate 1B (fixes a slice with 2 or more held-out groups that the leaderboard fails on): {'PASS' if gate_b else 'fail'}."
                 + (f" Worse than the reference on: {', '.join(hurt)}." if hurt else "")
                 + ("" if wins or single else " No slice improves enough."))

    # gate 1C: simpler with the same accuracy (fewer constants, ranked score no worse)
    gate_c = k < (ref["constants"] or 0) and ranked(cand, g) <= ranked(ref, g) and not hurt_off
    lines.append(f"Gate 1C (fewer constants, ranked score no worse than the reference, no slice worse by > {SLICE_HURT}): {'PASS' if gate_c else 'fail'}.")

    # gate 2: not the same predictions as a known formula (a refit or a rewrite of it)
    floor = getattr(problem, "FLOOR", 0.0)
    dup = []
    for p in board:
        if (p["constants"] or 0) > k:   # matching a bigger formula with fewer constants is a simplification (gate 1C)
            continue
        d = rmse(list(zip(cand["pred"], p["pred"])))
        if d < floor / 2:
            dup.append(f"{p['path']} (RMS difference {d:.4f})")
    gate2 = not dup
    # CREDIT.md: a formula whose predictions differ from the best one's by less than the noise floor on
    # average is the same result, a confirmation. Printed for the author; it does not change the gates.
    mad = sum(abs(a - b) for a, b in zip(cand["pred"], ref["pred"])) / max(1, len(ref["pred"]))
    credit_line = (f"CREDIT.md: mean absolute difference from the reference {ref['path']} is {mad:.4f} vs floor {floor:.4f}: "
                   + ("under the floor, so CREDIT.md counts it as a confirmation of that formula, not a new result."
                      if mad < floor else "at or above the floor, a different result."))
    lines.append(f"Gate 2 (not a refit of a known formula: in-sample predictions differ from each one with <= {k} constants by >= floor/2 = {floor / 2:.4f}): "
                 + ("PASS." if gate2 else "fail, same predictions as " + ", ".join(dup) + "."))
    lines.append(credit_line)

    # gate 3: the new part does the work (ablation)
    if abl:
        ka = abl["constants"] or 0
        need = PER_CONSTANT * max(1, k - ka)
        col = wins[0][0] if (gate_b and not gate_a) else g   # the column the claim rests on
        drop = abl["slices"][col] - cand["slices"][col]
        only_c = gate_c and not (gate_a or gate_b)
        gate3 = drop >= need or only_c
        lines.append(f"Gate 3 (removing the new part costs >= {need:.4f} on {col}): {'PASS' if gate3 else 'fail'}. "
                     f"Ablation {abl['slices'][col]:.4f}, candidate {cand['slices'][col]:.4f}, drop {drop:.4f}."
                     + (" (passes through gate 1C alone: a simpler formula needs no ablation)" if only_c and drop < need else ""))
    else:
        gate3 = False
        lines.append("Gate 3: fail, no --ablation file given (the candidate with its new part removed).")

    gate1 = gate_a or gate_b or gate_c
    ok = gate1 and gate2 and gate3
    # how far past its threshold the gate that passed is; a pass by a hair is weak
    margins = []
    if gate_a:
        margins.append(ranked(ref, g) - MARGIN_A - ranked(cand, g))
    if gate_b:
        margins += [best["slices"][c] - cand["slices"][c] - need for c, best, need in wins]
    if gate_c:
        margins.append(ranked(ref, g) - ranked(cand, g))
    weak = ok and max(margins) < WEAK_MARGIN
    lines += ["", f"Gates 1-3: {'PASS' if ok else 'FAIL'} (gate 1 via {'A' if gate_a else 'B' if gate_b else 'C' if gate_c else 'none'}). "
              "Gates 4-6 (literature, claims, limits) are checked by hand, see agents/novelty.md."]
    if ok:
        lines.append(f"Margin past the threshold: {max(margins):.4f}." + (
            f" WEAK: under {WEAK_MARGIN}. Say \"weak\" in the abstract and Limits; a fixed number chosen by"
            " looking at scores could account for it." if weak else ""))
    print("\n".join(lines))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({"problem": a.problem, "slices": cols, "reference": ref["path"],
                   "formulas": [{x: p[x] for x in ("path", "constants", "slices")} for p in board + [cand] + ([abl] if abl else [])],
                   "gate_1a": gate_a, "gate_1b": gate_b, "gate_1c": gate_c, "gate_2": gate2, "gate_3": gate3, "pass": ok, "weak": weak},
                  open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
