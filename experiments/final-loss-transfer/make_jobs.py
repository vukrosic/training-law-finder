"""50-run TinyStories grid for the final-loss transfer test (2026-11-27). Same lf protocol as the FineWeb rows
(train.py, XS, seq 64, 64 facts in window A, eval_seqs 64, Muon, warmup 20, clip 1.0); only --data changes."""
import json
def args(w, T, p, b=64, L=3, sched="cos", decay=None, mlf=0.0):
    s = ["opt=muon", "vocab=1024", f"batch={b}", "seq_len=64", "facts=64", "fkmax=128", "flog=0", "ffill=0", "fdrift=0", "gsplice=0",
         "fmarg=0", "gstep=1", f"lr={p}", f"mlr={p}", f"min_lr_frac={mlf}", f"sched={sched}"] + ([f"decay={decay}"] if decay else []) + \
        ["warmup=20", "clip=1.0", "amp=0", "mom=0.95", "mwd=0.0", "fwlo=0.2", "fwhi=0.45", f"d_model={w}", f"n_layers={L}",
         f"n_heads={max(1, w // 64)}", f"dense_hidden={2 * w}", "wlog=32"]
    return ["--method", "dense", "--size", "XS", "--data", "tinystories_v1024", "--eval_seqs", "64", "--steps", str(T), "--set"] + s
J = []
def add(w, T, p, b=64, L=3, sched="cos", decay=None, mlf=0.0):
    tag = f"ts_w{w}L{L}_T{T}_b{b}_p{p}_{sched}" + (f"{int(decay*100)}" if decay else "") + (f"_mlf{mlf}" if mlf else "")
    J.append(dict(tag=tag, args=args(w, T, p, b, L, sched, decay, mlf)))
for w in (32, 64, 128, 256):
    for T in (512, 1024, 2048, 4096): add(w, T, 0.008)                       # A: width x steps
for w in (64, 256):
    for T in (1024, 4096):
        for p in (0.002, 0.004, 0.016, 0.032): add(w, T, p)                  # B: lr
        add(w, T, 0.008, sched="const"); add(w, T, 0.008, sched="wsd", decay=0.2)   # C: schedule
for L in (1, 6): add(128, 2048, 0.008, L=L)                                  # D: depth
for b in (32, 128): add(128, 2048, 0.008, b=b)                               # E: batch
for w in (64, 256): add(w, 2048, 0.008, mlf=0.1)                             # F: lr floor
for w, T in ((512, 1024), (512, 2048), (96, 1024), (96, 2048)): add(w, T, 0.008)   # G: more widths
assert len(J) == 50 and len({j["tag"] for j in J}) == 50
# cheap runs first so a stop leaves a usable spread
J.sort(key=lambda j: int(j["args"][j["args"].index("--steps") + 1]) * (int([s for s in j["args"] if s.startswith("d_model=")][0][8:]) ** 2 + 4096))
open("jobs_ts.jsonl", "w").write("".join(json.dumps(j) + "\n" for j in J)); print(len(J))
