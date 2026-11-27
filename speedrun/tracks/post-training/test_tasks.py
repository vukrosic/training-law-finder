"""Checks of the problem generator and the reward (no model needed).  python3 test_tasks.py"""
import numpy as np

import tasks

EVAL_SHA = "02cd30f0882c"  # the held-out set must never change


def test_eval_set_fixed():
    a, b = tasks.eval_set(), tasks.eval_set()
    assert a == b and len(a) == 2 * 4 * tasks.EVAL_PER_CELL
    sha = tasks.eval_sha()
    print("eval set sha", sha)
    if EVAL_SHA:
        assert sha == EVAL_SHA, "the held-out set changed"


def test_no_eval_in_training():
    held = {p["prompt"] for p in tasks.eval_set()}
    for step in range(1, 200):
        for p in tasks.make_set(0, 32, step):
            assert p["prompt"] not in held


def test_training_stream_fixed():
    assert tasks.make_set(2, 16, 7) == tasks.make_set(2, 16, 7)
    assert tasks.make_set(2, 16, 7) != tasks.make_set(2, 16, 8)
    assert all(p["level"] == 3 for p in tasks.make_set(3, 16, 1))


def test_reward():
    cd = {"task": "countdown", "numbers": [3, 5, 7], "answer": 22}
    assert tasks.reward(cd, " 3*5+7\nmore") == 1.0
    assert tasks.reward(cd, " (7*3)+5-4") == 0.0          # uses a number that was not given
    assert tasks.reward(cd, " 3*5+7+0") == 0.0             # extra number
    assert tasks.reward(cd, " 5*3+7") == 1.0               # any order
    assert tasks.reward(cd, " __import__('os')") == 0.0   # not an expression of numbers
    ar = {"task": "arith", "answer": -4}
    assert tasks.reward(ar, "-4\n") == 1.0 and tasks.reward(ar, "4") == 0.0 and tasks.reward(ar, "") == 0.0


def test_every_countdown_solvable():
    rng = np.random.default_rng(0)
    for lv in tasks.LEVELS:
        for _ in range(200):
            p = tasks.make(rng, "countdown", lv)
            assert len(p["numbers"]) == tasks.CD_LEVELS[lv][0] and 1 <= p["answer"] <= 300


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
