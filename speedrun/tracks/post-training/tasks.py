"""Countdown and arithmetic problems with 4 difficulty levels, made by a fixed numpy generator, and their reward.

    from tasks import make_set, reward
    probs = make_set("train", level=2, n=64, step=0)   # training problems for step 0
    probs = eval_set()                                  # the fixed held-out set: 2 tasks x 4 levels x 40
    reward(probs[0], " 3*5+7")                          # 1.0 if the completion is right, else 0.0

Arithmetic: compute an expression of 2-4 whole numbers with + - *; the answer is one integer.
Countdown: use every given number exactly once with + - * (parentheses allowed) to make the target.
Level 1 is 2 small numbers, level 4 is 4 numbers up to 25 (LEVELS below). The prompt shows two solved
examples of the same task, so a base model (no chat tuning) knows the answer format.

The held-out set and the training stream come from different generator streams, and every held-out
problem is removed from the training stream, so no evaluation problem is trained on.
"""
import ast
import re

import numpy as np

TASKS = ("arith", "countdown")
# level: (how many numbers, largest number, operators)
LEVELS = {1: (2, 9, "+-"), 2: (2, 99, "+-*"), 3: (3, 20, "+-*"), 4: (4, 25, "+-*")}
CD_LEVELS = {1: (2, 10), 2: (3, 10), 3: (3, 25), 4: (4, 25)}
EVAL_PER_CELL = 40
EVAL_STREAM, TRAIN_STREAM = 20261127, 1

ARITH_HEAD = "Compute.\n3+4=7\n12-5*2=2\n"
CD_HEAD = ("Use every number once with + - * to make the target.\n"
           "numbers 2 3 5, target 11: 2*3+5\nnumbers 4 7, target 28: 4*7\n")


def _arith(rng, level):
    k, hi, ops = LEVELS[level]
    nums = rng.integers(1, hi + 1, size=k)
    expr = str(nums[0])
    for x in nums[1:]:
        expr += ops[rng.integers(len(ops))] + str(x)
    return {"task": "arith", "level": level, "prompt": f"{ARITH_HEAD}{expr}=", "answer": int(eval(expr))}  # noqa: S307 (digits and +-* only)


def _countdown(rng, level):
    k, hi = CD_LEVELS[level]
    while True:
        nums = [int(x) for x in rng.integers(1, hi + 1, size=k)]
        order = rng.permutation(k)
        expr = str(nums[order[0]])
        for i in order[1:]:
            op = "+-*"[rng.integers(3)]
            expr = f"({expr}){op}{nums[i]}" if op == "*" and rng.random() < 0.5 else f"{expr}{op}{nums[i]}"
        target = int(eval(expr))  # noqa: S307
        if 1 <= target <= 300:
            break
    shown = " ".join(str(x) for x in sorted(nums))
    return {"task": "countdown", "level": level, "numbers": sorted(nums), "answer": target,
            "prompt": f"{CD_HEAD}numbers {shown}, target {target}:"}


def make(rng, task, level):
    return _arith(rng, level) if task == "arith" else _countdown(rng, level)


def eval_set():
    """The fixed held-out set: 2 tasks x 4 levels x EVAL_PER_CELL problems, always the same."""
    rng = np.random.default_rng(EVAL_STREAM)
    return [make(rng, t, lv) for t in TASKS for lv in LEVELS for _ in range(EVAL_PER_CELL)]


def eval_sha():
    """First 12 hex digits of the sha256 of the held-out set (test_tasks.py pins it)."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(eval_set(), sort_keys=True).encode()).hexdigest()[:12]


_EVAL_PROMPTS = None


def make_set(level, n, step, tasks=TASKS):
    """n training problems for one step, half of each task (level 0 = a mix of all levels). Never a held-out prompt."""
    global _EVAL_PROMPTS
    if _EVAL_PROMPTS is None:
        _EVAL_PROMPTS = {p["prompt"] for p in eval_set()}
    rng = np.random.default_rng([TRAIN_STREAM, step])
    out = []
    while len(out) < n:
        lv = level or int(rng.integers(1, 5))
        p = make(rng, tasks[len(out) % len(tasks)], lv)
        if p["prompt"] not in _EVAL_PROMPTS:
            out.append(p)
    return out


def _first_line(completion):
    return completion.split("\n")[0].strip()


def _safe_value(expr):
    """Value of an expression of whole numbers with + - * and parentheses, or None if it is anything else."""
    if not expr or len(expr) > 60 or not re.fullmatch(r"[\d+\-*() ]+", expr):
        return None, []
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None, []
    nums = []

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            nums.append(n.value)
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = ev(n.left), ev(n.right)
            return a + b if isinstance(n.op, ast.Add) else a - b if isinstance(n.op, ast.Sub) else a * b
        raise ValueError
    try:
        return ev(tree), nums
    except (ValueError, RecursionError):
        return None, []


def reward(problem, completion):
    """1.0 for a right answer, 0.0 otherwise. Only the first line of the completion is read."""
    line = _first_line(completion)
    if problem["task"] == "arith":
        m = re.match(r"-?\d+", line)
        return float(m is not None and int(m.group(0)) == problem["answer"])
    value, nums = _safe_value(line)
    return float(value == problem["answer"] and sorted(nums) == problem["numbers"])
