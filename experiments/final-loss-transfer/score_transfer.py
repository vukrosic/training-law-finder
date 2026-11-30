"""Score the final-loss formula on second-dataset runs (data transfer test, 2026-11-27).

    python3 score_transfer.py <train.py output .jsonl or .jsonl.gz>

(a) lr_area fitted on all 1,163 FineWeb-Edu rows, predicting the new rows unchanged.
(b) the same fit, with only E, a0 and b0 refitted on the new rows (leave one width out).
(c) full refit on the new rows (leave one width out); needs at least 13 rows per training split.
"""
import gzip, json, math, os, sys
import numpy as np
from scipy.optimize import least_squares
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from core import score as S

def to_row(r):
    c = r["config"]
    return {"width": c["d_model"], "layers": c["n_layers"], "heads": c["n_heads"], "hidden": c["dense_hidden"],
            "params": r["params"], "nonemb_params": r["nonemb_params"], "batch": c["batch"], "seq": c["seq_len"],
            "steps": r["steps"], "tokens": r["tokens"], "sched": c["sched"], "peak": c["lr"], "mlr": c["mlr"],
            "wd": c["mwd"], "min_lr_frac": c["min_lr_frac"], "warmup": c["warmup"], "decay": c["decay"],
            "momentum": c["mom"]}

def rmse(p, y): return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))

def main(path):
    op = gzip.open if path.endswith(".gz") else open
    new = [json.loads(l) for l in op(path, "rt") if l.strip()]
    new = [r for r in new if r.get("val_loss") is not None and math.isfinite(r["val_loss"])]
    X = [to_row(r) for r in new]; y = np.array([r["val_loss"] for r in new]); w = np.array([x["width"] for x in X])
    prob = S.load_problem("final-loss"); keep = S.visible_columns(prob)
    fw = prob.rows(); FX = [{k: v for k, v in r.items() if k in keep} for r in fw]; Fy = [prob.target(r) for r in fw]
    f = S.load_module(os.path.join(ROOT, "problems/final-loss/formulas/lr_area.py"), "lr_area")
    p = f.fit(FX, Fy); C = f.cols(X)
    pa = f.loss(p, C)
    print(f"{len(X)} rows, widths {sorted(set(w.tolist()))}, mean loss {y.mean():.4f}")
    print(f"(a) unchanged:            RMSE {rmse(pa, y):.4f}  mean bias {np.mean(pa - y):+.4f}")
    idx = [0, 1, 3]   # E, a0, b0
    def refit(tr):
        def r(q):
            pp = p.copy(); pp[idx] = q; return f.loss(pp, C[tr]) - y[tr]
        q = least_squares(r, p[idx]).x; pp = p.copy(); pp[idx] = q; return pp
    per = []
    for g in sorted(set(w.tolist())):
        tr, te = w != g, w == g
        per.append(rmse(f.loss(refit(tr), C[te]), y[te]))
    print(f"(b) E, a0, b0 refitted:   score 1 {np.mean(per):.4f}  per width {[round(v, 4) for v in per]}  in-sample {rmse(f.loss(refit(np.ones(len(y), bool)), C), y):.4f}")
    per = []
    for g in sorted(set(w.tolist())):
        tr, te = w != g, w == g
        if tr.sum() <= f.CONSTANTS: per = None; break
        pp = least_squares(lambda q: f.loss(q, C[tr]) - y[tr], p, bounds=(f.LO, f.HI)).x
        per.append(rmse(f.loss(pp, C[te]), y[te]))
    print("(c) full refit:           " + ("not possible yet (fewer rows than constants in a split)" if per is None else f"score 1 {np.mean(per):.4f}"))
    print("FineWeb score 1 of lr_area: 0.0839")

if __name__ == "__main__":
    main(sys.argv[1])
