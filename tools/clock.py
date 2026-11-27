"""The clock of a fixed-time paper (agents/one-hour.md). Keeps work/one-hour/CLOCK and STAGES.md.

    python3 tools/clock.py start             # minute 0: makes work/one-hour/ (an older one is renamed), starts the clock
    python3 tools/clock.py stage "search"    # a stage begins: appends a line to STAGES.md, prints the minute
    python3 tools/clock.py                   # prints the minute, the current stage and the planned one
    python3 tools/clock.py report            # minutes per stage, as a table for the report and the paper

--minutes N sets the length (default 60) on start.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work", "one-hour")
PLAN = [(0, "start and machine"), (3, "problem"), (6, "what is known"), (12, "formula search"),
        (35, "gates"), (40, "writing"), (52, "check and build"), (57, "report")]


def now_min(start):
    return max(0.0, (time.time() - start) / 60)


def read():
    if not os.path.exists(os.path.join(W, "CLOCK")):
        raise SystemExit("no clock: run  python3 tools/clock.py start")
    start, total = open(os.path.join(W, "CLOCK")).read().split()
    stages = []
    if os.path.exists(os.path.join(W, "STAGES.md")):
        for ln in open(os.path.join(W, "STAGES.md")):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) == 2 and cells[1].replace(".", "").isdigit():
                stages.append((cells[0], float(cells[1])))
    return float(start), float(total), stages


def planned(minute, total):
    scale = total / 60
    name = PLAN[0][1]
    for m, n in PLAN:
        if minute >= m * scale:
            name = n
    return name


def main():
    args = sys.argv[1:]
    total = 60.0
    if "--minutes" in args:
        i = args.index("--minutes")
        total = float(args[i + 1])
        del args[i:i + 2]
    cmd = args[0] if args else "status"
    if cmd == "start":
        if os.path.isdir(W):
            old = W + "-old-" + time.strftime("%m%d-%H%M%S")
            os.rename(W, old)
            print("an earlier run was moved to " + os.path.relpath(old, ROOT))
        os.makedirs(os.path.join(W, "formulas"))
        open(os.path.join(W, "CLOCK"), "w").write(f"{int(time.time())} {total:g}\n")
        open(os.path.join(W, "STAGES.md"), "w").write("| stage | start minute |\n|---|---|\n| start and machine | 0.0 |\n")
        print(f"clock started: {total:g} minutes, scratch folder work/one-hour/")
        return
    start, total, stages = read()
    m = now_min(start)
    if cmd == "stage":
        name = " ".join(args[1:]).strip() or "unnamed"
        with open(os.path.join(W, "STAGES.md"), "a") as f:
            f.write(f"| {name} | {m:.1f} |\n")
        print(f"minute {m:.1f} of {total:g}: {name} (planned now: {planned(m, total)})")
    elif cmd == "report":
        rows = stages + [("end", m)]
        print("| stage | from | to | minutes |\n|---|---|---|---|")
        for (n, a), (_, b) in zip(rows, rows[1:]):
            print(f"| {n} | {a:.1f} | {b:.1f} | {b - a:.1f} |")
        print(f"total {m:.1f} of {total:g} minutes")
    else:
        cur = stages[-1][0] if stages else "?"
        print(f"minute {m:.1f} of {total:g}, {total - m:.1f} left. Stage: {cur}. Planned now: {planned(m, total)}.")


if __name__ == "__main__":
    main()
