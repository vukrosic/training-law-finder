"""Draft problem: how much does RL post-training raise held-out accuracy?

Data: data/llm.jsonl.gz, made by ../to_rows.py from train.py results (SmolLM2 135M, 360M, 1.7B; GRPO with LoRA on
Countdown and arithmetic). Target: `dacc` at one evaluation point (accuracy on the 320 held-out problems minus the base model's).
Not in problems/ yet: see ../README.md for what it needs first.
"""
import gzip
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

GROUP_BY = "rl_lr"
TARGET = "dacc"
MIN_GROUP = 5
FLOOR = None  # set from ../to_rows.py once CPU/GPU pairs exist


def rows(family=None):
    path = os.path.join(HERE, "data", "llm.jsonl.gz")
    with gzip.open(path, "rt") as f:
        out = [dict(json.loads(line), model_family="llm") for line in f if line.strip()]
    return [r for r in out if family in (None, "llm")]


def target(r):
    return r["dacc"]


def group(r):
    return r["rl_lr"]
