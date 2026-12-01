"""Write the run grids that fill the gaps in the frozen runs. Nothing here trains anything.

    python3 grids/make_grids.py

Each grid folder gets
  a4000.jsonl  one job per line for one GPU (tag, arguments, settings); the queue adds its own paths
  mac.jsonl    the part that fits the Mac (each process under 2 GB on CPU), same lines without root/out/--device
  plan.json    run counts and rough cost
The A4000 file holds every run, the Mac file a copy of the small ones, so whoever runs the grid picks one machine per run.
Tags start with `tlfg<n>_` so they never clash with other tags; a run whose tag already has a result is skipped.

Rough cost model (stated in plan.json): A4000 card-seconds per run = max(40, 6 * N * tokens / 2.5e12), where N counts all
parameters; 40 s is the measured average of small runs on one A4000 (about 93 per hour). Mac CPU seconds =
max(120, 6 * N * tokens / 2e10), calibrated on w64 L3 512 steps = 171 s (problems/forgetting/README.md).
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MAC_MAX_S = 1200   # a Mac run longer than 20 min goes to the A4000 only
LR8 = [0.002, 0.00283, 0.004, 0.00566, 0.008, 0.0113, 0.016, 0.0226]


def shape(width):
    return {"d_model": width, "n_heads": max(1, width // 64), "dense_hidden": 2 * width}


def params(width, layers, vocab):
    return 12 * layers * width * width + 2 * vocab * width


def lf_args(width, layers, steps, peak, sched="cos", wd=0.0, fwlo=0.2, fwhi=0.45, glrx=None, batch=64, seq=64):
    """Same settings as the frozen lf runs (problems/forgetting-curve): vocab 1024, Muon, 64 facts shown 1-128 times."""
    s = shape(width)
    sets = ["opt=muon", "vocab=1024", f"batch={batch}", f"gacc={max(1, batch * seq // 4096)}", "facts=64", "fkmin=1",
            "fkmax=128", "flog=0", "ffill=0", "fdrift=0", "gsplice=0", "fmarg=0", "gstep=1", f"lr={peak}", f"mlr={peak}",
            f"sched={sched}", "min_lr_frac=0.0", "warmup=20", "decay=0.5", f"mwd={wd}", f"fwlo={fwlo}", f"fwhi={fwhi}",
            f"d_model={s['d_model']}", f"n_layers={layers}", f"n_heads={s['n_heads']}", f"dense_hidden={s['dense_hidden']}",
            f"seq_len={seq}", "wlog=32", "fref=32"]
    if glrx is not None:
        sets.append(f"glrx={glrx}")
    args = ["--method", "dense", "--size", "XS", "--data", "fineweb_v1024", "--eval_seqs", "64", "--steps", str(steps), "--set", *sets]
    return args, params(width, layers, 1024), steps * batch * seq


def fm_args(width, layers, steps, peak, n_facts, kmax=256):
    """Same settings as the frozen fact-memorization runs: vocab 8192, size S (batch 16, seq 256), facts through all of training."""
    s = shape(width)
    args = ["--method", "dense", "--size", "S", "--data", "fineweb", "--steps", str(steps), "--eval_seqs", "256", "--set",
            f"lr={peak}", f"facts={n_facts}", f"fkmax={kmax}", f"d_model={s['d_model']}", f"n_layers={layers}",
            f"n_heads={max(2, s['n_heads'])}", f"dense_hidden={s['dense_hidden']}", "opt=muon", f"mlr={peak}"]
    return args, params(width, layers, 8192), steps * 16 * 256


def gpu_s(n, tok):
    return max(40.0, 6 * n * tok / 2.5e12)


def mac_s(n, tok):
    return max(120.0, 6 * n * tok / 2e10)


def write(name, question, measures, rows, mac_ok):
    d = os.path.join(HERE, name)
    os.makedirs(d, exist_ok=True)
    gpu_lines, mac_lines, gs, ms = [], [], 0.0, 0.0
    for tag, (args, n, tok), draw in rows:
        g = gpu_s(n, tok)
        gs += g
        mem = 6 if draw["width"] >= 768 else 4 if draw["width"] >= 512 else 2
        draw = {**draw, "order": f"tlf grid {name}: {question}", "est_gpu_s": round(g), "params": n, "tokens": tok}
        gpu_lines.append({"tag": tag, "args": args + ["--device", "cuda"], "prio": 1, "mem_gb": mem,
                          "timeout_min": max(60, int(3 * g / 60)), "draw": draw})
        m = mac_s(n, tok)
        if mac_ok(draw) and m <= MAC_MAX_S:
            ms += m
            mac_lines.append({"tag": tag, "args": args, "draw": {**draw, "machine": "mac", "est_s": round(m)}})
    for fn, lines in (("a4000.jsonl", gpu_lines), ("mac.jsonl", mac_lines)):
        with open(os.path.join(d, fn), "w") as f:
            for j in lines:
                f.write(json.dumps(j) + "\n")
    tags = [j["tag"] for j in gpu_lines]
    assert len(tags) == len(set(tags)), name
    plan = {"question": question, "measures": measures, "runs": len(gpu_lines),
            "a4000_card_hours": round(gs / 3600, 1), "mac_runs": len(mac_lines), "mac_cpu_hours": round(ms / 3600, 1),
            "a4000_hours_without_mac_part": round((gs - sum(gpu_s(*r[1][1:]) for r in rows if mac_ok(r[2]) and mac_s(*r[1][1:]) <= MAC_MAX_S)) / 3600, 1)}
    json.dump(plan, open(os.path.join(d, "plan.json"), "w"), indent=1)
    return plan


def small(draw, max_width=128, max_layers=4, max_steps=2048):
    return draw["width"] <= max_width and draw["layers"] <= max_layers and draw["steps"] <= max_steps


def main():
    plans = {}

    # Grid 2: learning rate vs width and depth under Muon. 5 widths x 4 depths x 8 learning rates, cos, 1024 steps.
    rows = []
    for w in (64, 128, 256, 512, 1024):
        for L in (2, 4, 8, 12):
            for p in LR8:
                rows.append((f"tlfg2_w{w}_L{L}_p{p}", lf_args(w, L, 1024, p), {"width": w, "layers": L, "steps": 1024, "peak": p}))
    plans["lr-width-depth"] = write(
        "lr-width-depth", "how does final loss (and facts kept) change with the learning rate, and does the curve move with width and depth?",
        "val_loss and kept against peak learning rate for each (width, depth); where the bottom of the curve sits and how wide it is",
        rows, small)

    # Grid 1: forgetting vs the learning rate DURING the fact window. sched=const, lr = window (and pre-window) rate,
    # glrx = after-window rate / window rate. Widths 64-1024 at 1024 steps; widths 64-256 also at 2048 steps, which doubles
    # the learning-rate sum after the window at the same rate.
    rows = []
    WL = (0.002, 0.004, 0.008, 0.016)
    for w in (64, 128, 256, 512, 1024):
        for T in ((1024, 2048) if w <= 256 else (1024,)):
            for pw in WL:
                for pa in WL:
                    rows.append((f"tlfg1_w{w}_T{T}_win{pw}_aft{pa}", lf_args(w, 3, T, pw, sched="const", glrx=round(pa / pw, 6)),
                                 {"width": w, "layers": 3, "steps": T, "window_lr": pw, "after_lr": pa, "peak": pw}))
    plans["window-lr"] = write(
        "window-lr", "how does the share of facts kept depend on the learning rate while the facts are shown, separately from the learning-rate sum after them?",
        "kept curve against window rate at fixed after-window rate and sum (and the reverse), per width",
        rows, small)

    # Grid 3: recall vs repeats x width x depth. Facts shown through all of training (fact-memorization testbed);
    # each run already reads repeats k = 1..256, so the grid is over width, depth and number of facts.
    rows = []
    for w in (64, 128, 256, 512, 1024):
        for L in ((2, 4) if w == 1024 else (2, 4, 8, 12)):
            for nf in (360, 1440, 5760):
                rows.append((f"tlfg3_w{w}_L{L}_N{nf}", fm_args(w, L, 4000, 0.004, nf),
                             {"width": w, "layers": L, "steps": 4000, "n_facts": nf, "peak": 0.004}))
    plans["repeats-width-depth"] = write(
        "repeats-width-depth", "how does the loss on a fact seen k times change with width and depth, at a fixed number of facts?",
        "bits on facts against k for each (width, depth, number of facts); the k where a fact flips from unknown to known",
        rows, lambda d: d["width"] <= 128 and d["layers"] <= 4)

    # Grid 4: forgetting curve over time, at the widths and learning rates the frozen runs miss
    # (widths 24-56 have one rate, 768 only depth 10, 1024/2048 have 2-5 rates). L3, window A, wlog=32 gives 17 readings.
    rows = []
    for w in (32, 48, 96, 192, 768, 1024):
        for p in (0.002, 0.004, 0.008, 0.016, 0.032):
            for sc in ("cos", "const"):
                rows.append((f"tlfg4_w{w}_p{p}_{sc}", lf_args(w, 3, 1024, p, sched=sc), {"width": w, "layers": 3, "steps": 1024, "peak": p, "sched": sc}))
    for p in (0.002, 0.004, 0.008, 0.016):
        rows.append((f"tlfg4_w2048_p{p}_cos", lf_args(2048, 3, 1024, p), {"width": 2048, "layers": 3, "steps": 1024, "peak": p, "sched": "cos"}))
    plans["forgetting-over-time"] = write(
        "forgetting-over-time", "how does the share of facts kept fall with time after the window, across widths and learning rates the frozen runs miss?",
        "kept against steps after the window (17 readings per run) per width and peak; whether one clock fits all widths",
        rows, small)

    json.dump(plans, open(os.path.join(HERE, "plans.json"), "w"), indent=1)
    for k, v in plans.items():
        print(k, v)


if __name__ == "__main__":
    main()
