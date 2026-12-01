"""Problem: how well does a language model know a fact it saw k times during training?

Data: data/llm.jsonl.gz, real training runs (decoder-only, 8,192-token vocabulary, Muon or Adam, widths 64-512,
2-12 layers, 500-16,000 steps). Each run mixes N made-up facts (180 to 18,410) into its training text for the
whole run; each fact is shown k times, with k spread from 1 to 64 or 256. At the end, each fact's answer is scored.
Each run gives one row per repeat count k (8 or 9 rows per run).
Target: fact_bits, the mean loss in bits on the answers of the facts seen k times (lower = known better;
about 13-20 bits for a fact seen once, near 1 bit for a fact seen 256 times).
Grouped by width, so a formula must predict model sizes it never saw.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from core.rows import problem_rows, vocab  # noqa: E402

GROUP_BY = "width"
TARGET = "fact_bits"   # column target() reads; never shown to a formula
MIN_GROUP = 5
FLOOR = 1.10   # pooled SD of fact_bits over runs with the same visible settings (135 groups, 333 rows; most differ in which facts were drawn)

SOURCE = {"llm": "runs.jsonl.gz"}
COLUMNS = ["tag", "machine", "width", "layers", "heads", "hidden", "batch", "seq", "steps", "sched", "peak", "mlr",
           "wd", "min_lr_frac", "warmup", "params", "nonemb_params", "tokens"]
# training settings these runs may carry; any other setting means a different protocol
PLAIN = {"facts", "fseed", "fwhi", "fwlo", "fkmax", "opt", "sched", "lr", "mlr", "d_model", "n_layers", "n_heads",
         "dense_hidden", "steps", "batch", "seq_len", "vocab", "warmup", "min_lr_frac", "decay"}


def select(r):
    """Facts shown through all of training (fwlo 0, fwhi 1), dense model, Muon or Adam, no bf16, no other
    protocol change (cfg holds only the PLAIN settings), not a branched run."""
    return (r.get("family") != "sl" and r.get("fwlo") == 0 and r.get("fwhi") == 1 and bool(r.get("bits_by_k"))
            and r.get("method") == "dense" and r.get("opt") in ("muon", "base") and not r.get("amp")
            and set((r.get("cfg") or {}).keys()) <= PLAIN and vocab(r) == 8192)


def project(r):
    out = {k: r.get(k) for k in COLUMNS}
    out["opt"] = "adam" if r["opt"] == "base" else "muon"
    out["n_facts"] = r["F"]
    out["vocab"] = vocab(r)
    out["k_max"] = r["k"][1]
    out["bits_by_k"] = {str(k): round(v, 4) for k, v in r["bits_by_k"].items()}
    return out


def rows(family=None):
    """One row per (run, repeat count k)."""
    out = []
    for r in problem_rows("fact-memorization", family):
        base = {k: v for k, v in r.items() if k != "bits_by_k"}
        for k, v in sorted(r["bits_by_k"].items(), key=lambda kv: int(kv[0])):
            d = dict(base)
            d.update(k_rep=int(k), fact_bits=v)
            out.append(d)
    return out


def target(r):
    return r["fact_bits"]


def group(r):
    return r["width"]
