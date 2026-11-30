"""Turn train.py result lines into problem rows for the two draft problems.

    python3 problems/to_rows.py logs/runs.jsonl     # writes rl-gain/data and rl-forgetting/data (gitignored)

Columns (to add to core/columns.yaml when a draft moves to problems/):
  setting:  rl_model (name), base_params, acc0 and loss0 (the base model, measured before training starts),
            steps, rl_flops, prompts, group_size, rl_lr, kl_beta, level, lora_r, temp
  measured: kl_last, reward_last
  target:   dacc (rl-gain), dloss (rl-forgetting); acc and loss are kept as measured
  id:       tag, device
"""
import gzip
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("rl_model", "prompts", "group_size", "rl_lr", "kl_beta", "level", "lora_r", "temp", "steps")


def rows_of(r):
    """One row per evaluation point after step 0."""
    base = {"tag": r["tag"], "device": r["device"], "rl_model": r["model"], "base_params": r["params"],
            "acc0": r["acc0"], "loss0": r["loss0"], "prompts": r["prompts"], "group_size": r["group"],
            "rl_lr": r["lr"], "kl_beta": r["beta"], "level": r["level"], "lora_r": r["lora_r"], "temp": r["temp"],
            "kl_last": r["kl_last"]}
    out = []
    for c in r["curve"]:
        if c["step"] == 0:
            continue
        out.append({**base, "steps": c["step"], "rl_flops": c["rl_flops"], "acc": c["acc"], "loss": c["loss"],
                    "dacc": c["acc"] - r["acc0"], "dloss": c["loss"] - r["loss0"], "reward_last": c.get("reward")})
    return out


def floor(rows, target):
    """RMS of (a - b) / sqrt(2) over pairs with the same settings measured on two devices."""
    by = defaultdict(dict)
    for x in rows:
        by[tuple(x[k] for k in KEYS)][x["device"]] = x[target]
    d = [(v[a] - v[b]) / math.sqrt(2) for v in by.values() if len(v) >= 2 for a, b in [sorted(v)[:2]]]
    return (math.sqrt(sum(x * x for x in d) / len(d)), len(d)) if d else (None, 0)


def main():
    rows = []
    for path in sys.argv[1:]:
        with open(path) as f:
            rows += [x for line in f if line.strip() for x in rows_of(json.loads(line))]
    for name, target in (("rl-gain", "dacc"), ("rl-forgetting", "dloss")):
        os.makedirs(os.path.join(HERE, name, "data"), exist_ok=True)
        with gzip.open(os.path.join(HERE, name, "data", "llm.jsonl.gz"), "wt") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
        fl, n = floor(rows, target)
        groups = defaultdict(int)
        for x in rows:
            groups[x["rl_lr"]] += 1
        print(f"{name}: {len(rows)} rows, {sum(v >= 5 for v in groups.values())} lr groups with 5+ rows, "
              f"floor {fl if fl is None else round(fl, 4)} from {n} device pairs")


if __name__ == "__main__":
    main()
