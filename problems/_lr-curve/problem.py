"""Problem: predict the whole loss-vs-learning-rate curve of a language model from its size and training length.

How does final validation loss change with the peak learning rate, and how does that curve move with
width, depth and steps? A formula sees width, layers, steps, the peak learning rate and the other
settings, and predicts the final val_loss at every learning rate of a sweep.

Data: data/llm.jsonl.gz, plain dense Muon runs with a 1,024-token vocabulary (select() below), kept only
when their sweep (all settings equal except the learning rate) has at least MIN_LRS distinct peak
learning rates. build.py makes it; until grid 2 (tlfg2_*, widths 64-1024 x 2-12 layers x 8 learning
rates) is in the Hugging Face table there are too few sweeps, so this folder starts with "_" and
tools/check.py skips it. See README.md.
Target: val_loss (nats per token on held-out FineWeb text) at the end of training.
Grouped by width, so a formula must predict the curve at a model width it never saw.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from core.rows import problem_rows, vocab  # noqa: E402

GROUP_BY = "width"
TARGET = "val_loss"
MIN_GROUP = 5   # widths with fewer rows are left out when the data is built
MIN_LRS = 5     # a sweep needs at least this many distinct peak learning rates
FLOOR = 0.0019  # the final-loss floor (same trainer, same eval set); build.py prints the floor measured here,
                # which replaces this once 10+ settings are repeated (README.md "Noise floor")

SOURCE = {"llm": "runs.jsonl.gz"}
COLUMNS = ["tag", "machine", "device", "width", "layers", "heads", "hidden", "batch", "seq", "steps", "sched",
           "peak", "mlr", "wd", "min_lr_frac", "warmup", "decay", "momentum", "params", "nonemb_params",
           "tokens", "val_loss", "val_bpb"]
# every setting except the learning rate: rows with the same SWEEP_KEY form one sweep
SWEEP_KEY = ["width", "layers", "heads", "hidden", "batch", "seq", "steps", "sched", "wd", "min_lr_frac",
             "warmup", "decay", "momentum"]


def select(r):
    """Same plain runs as final-loss, plus runs whose only protocol difference is a weak fact probe.

    final-loss keeps protocol "lf" only. A run with a per-step fact trace whose facts were barely learned
    gets protocol "other" with dev == ["amp<1"]; a run without the trace gets "end_only". Neither changes
    the language-model training, so both are kept here when no other knob differs (dev empty).
    """
    dev = [d for d in (r.get("dev") or []) if d != "amp<1"]
    return (r.get("val_loss") is not None and math.isfinite(r["val_loss"]) and r["val_loss"] < 8
            and r.get("method") == "dense" and r.get("opt") == "muon" and vocab(r) == 1024
            and r.get("protocol") in ("lf", "other", "end_only") and not dev
            and r.get("window") == "A" and r.get("clip") == 1.0
            and not r.get("amp") and r.get("sched") in ("const", "cos", "wsd")
            and r.get("peak") and r.get("mlr") == r.get("peak"))


def sweep_id(r):
    return "|".join(str(r.get(k)) for k in SWEEP_KEY)


def project(r):
    o = {k: r.get(k) for k in COLUMNS}
    o["sweep"] = sweep_id(r)
    return o


def keep(rows):
    """Drop sweeps with fewer than MIN_LRS distinct peak learning rates (run before MIN_GROUP)."""
    lrs = {}
    for r in rows:
        lrs.setdefault(r["sweep"], set()).add(r["peak"])
    return [r for r in rows if len(lrs[r["sweep"]]) >= MIN_LRS]


def rows(family=None):
    return problem_rows(os.path.basename(HERE), family)


def target(r):
    return r["val_loss"]


def group(r):
    return r["width"]
