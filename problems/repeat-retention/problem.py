"""Problem: how much does showing a fact more times help it survive later training?

Data: data/llm.jsonl.gz, the same real training runs as forgetting-curve (decoder-only, Muon, 1,024-token
vocabulary, widths 24-2048). 64 facts are shown only inside a window of training (A = 20%-45% of steps,
B = 45%-70%), each fact k times with k = 1, 2, 4, ... 128. After the window the model trains on plain text.
At the end of training, each fact's answer is scored. Each run gives one row per repeat count k = 2 ... 128.
Target: gain_bits = (loss in bits on facts seen once) - (loss in bits on facts seen k times), at the end of
training: the knowledge that the extra repeats bought and that is still there. Higher = more kept.
Grouped by width (widths with at least 5 runs), so a formula must predict model sizes it never saw.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from core.rows import problem_rows, vocab  # noqa: E402

GROUP_BY = "width"
TARGET = "gain_bits"   # column target() reads; never shown to a formula
MIN_GROUP = 5
FLOOR = 0.167   # pooled SD of gain_bits over runs with identical settings (see README)

SOURCE = {"llm": "runs.jsonl.gz"}
COLUMNS = ["tag", "machine", "width", "layers", "heads", "hidden", "batch", "seq", "steps", "sched", "peak", "mlr",
           "wd", "min_lr_frac", "warmup", "decay", "momentum", "window", "fwlo", "fwhi", "params", "nonemb_params",
           "tokens"]


def select(r):
    """The forgetting-curve runs (protocol lf, dense Muon, 64 facts, clipping 1.0, no bf16, const / cos / wsd)
    that have the end-of-run probe per repeat count."""
    return (r.get("protocol") == "lf" and r.get("method") == "dense" and r.get("opt") == "muon"
            and vocab(r) == 1024 and r.get("F") == 64 and r.get("clip") == 1.0 and not r.get("amp")
            and r.get("sched") in ("const", "cos", "wsd") and bool(r.get("lr")) and bool(r.get("bits_by_k"))
            and "1" in r["bits_by_k"])


def project(r):
    out = {k: r.get(k) for k in COLUMNS}
    out["S_end"] = round(sum(r["lr"]), 6)
    out["n_after"] = len(r["lr"])
    out["bits_by_k"] = {str(k): round(v, 4) for k, v in r["bits_by_k"].items()}
    return out


def rows(family=None):
    """One row per (run, repeat count k >= 2)."""
    out = []
    for r in problem_rows("repeat-retention", family):
        base = {k: v for k, v in r.items() if k != "bits_by_k"}
        b1 = r["bits_by_k"]["1"]
        for k, v in sorted(r["bits_by_k"].items(), key=lambda kv: int(kv[0])):
            if int(k) < 2:
                continue
            d = dict(base)
            d.update(k_rep=int(k), gain_bits=round(b1 - v, 4))
            out.append(d)
    return out


def target(r):
    return r["gain_bits"]


def group(r):
    return r["width"]
