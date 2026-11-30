"""Reruns every claim of a paper draft and checks that its number comes out again.

    python3 tools/verify_claims.py drafts/<slug>

CLAIMS.md in the draft folder holds one table row per claim:

    | # | claim | number | command |
    |---|---|---|---|
    | 1 | score 1 of the new formula | 0.0398 | `python3 core/score.py forgetting drafts/<slug>/formula.py` |

Each command runs from the repo root (so it works on a fresh clone) and must print the number exactly as
written in the "number" column. A claim passes when its number appears in the output as a whole token.
Exit code 0 when every claim passes. Commands are run one at a time at nice 10, with a 300 s limit each.
"""
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def claims(path):
    out = []
    for ln in open(path):
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) < 4 or not cells[0].isdigit():
            continue
        cmd = re.search(r"`([^`]+)`", cells[3])
        out.append((cells[0], cells[1], cells[2], cmd.group(1) if cmd else ""))
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = sys.argv[1]
    path = os.path.join(folder, "CLAIMS.md")
    if not os.path.exists(path):
        raise SystemExit(f"no {path}: write one row per claim (see this script's header)")
    rows = claims(path)
    if not rows:
        raise SystemExit(f"{path} has no claim rows like '| 1 | claim | 0.0398 | `command` |'")
    cache, fails = {}, 0
    for n, claim, number, cmd in rows:
        if not cmd:
            print(f"FAIL {n}: no command in backticks")
            fails += 1
            continue
        if cmd not in cache:
            t = time.time()
            try:
                p = subprocess.run(["nice", "-n", "10", "sh", "-c", cmd], cwd=ROOT, capture_output=True, text=True, timeout=300)
                cache[cmd] = (p.stdout + p.stderr, time.time() - t)
            except subprocess.TimeoutExpired:
                cache[cmd] = ("", 300.0)
        out, sec = cache[cmd]
        ok = re.search(r"(?<![\d.])" + re.escape(number) + r"(?![\d])", out) is not None
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {n}: {number}  {claim}  ({sec:.1f} s)")
        if not ok:
            print("     command: " + cmd + "\n     output (last 5 lines): " + " / ".join(out.strip().splitlines()[-5:]))
    print(f"{len(rows) - fails} of {len(rows)} claims reproduce")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
