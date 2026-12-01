# Run grids that fill the gaps in the frozen runs

Written 2026-11-27 by `python3 grids/make_grids.py`. Each line is one training job: its tag, the command-line arguments of the facts testbed and the settings it fills (`draw`). Grids 1-3 were queued on 2026-11-27; [prereg/README.md](../prereg/README.md) lists how many runs had finished when their predictions were frozen, and `tools/prereg_grids.py --grids grids` reads this folder. Results are not in this repo yet.

Each folder: `a4000.jsonl` (every run, live queue format), `mac.jsonl` (copy of the runs that fit the Mac: width ≤ 128, ≤ 4 layers on CPU, under 20 min each), `plan.json` (counts and cost). Pick one machine per run; tags start with `tlfg<n>_`.

| grid | question | runs | A4000 card-hours | Mac part |
|---|---|---|---|---|
| [lr-width-depth](lr-width-depth/) (grid 2) | how does final loss (and facts kept) change with the learning rate, and does the curve move with width and depth? widths 64-1024 × depths 2/4/8/12 × 8 rates 0.002-0.0226, cos, 1024 steps | 160 | 10.7 | 24 runs, 3.4 h |
| [window-lr](window-lr/) (grid 1) | how does the share of facts kept depend on the rate while the facts are shown, apart from the rate sum after them? `sched=const`, window rate × after-window rate (`glrx` = after / window), 4 × 4, widths 64-1024, plus 2048 steps for widths 64-256 | 128 | 3.4 | 48 runs, 9.4 h |
| [repeats-width-depth](repeats-width-depth/) (grid 3) | how does the loss on a fact seen k times change with width and depth? fact-memorization testbed (vocab 8192, size S, facts through all of training, 4000 steps), widths 64-1024 × depths 2-12 × 360/1440/5760 facts | 54 | 9.2 | none (each run over 20 min on CPU) |
| [forgetting-over-time](forgetting-over-time/) (grid 4) | how does the share kept fall with time after the window, at widths and rates the frozen runs miss? widths 32/48/96/192/768/1024 × 5 rates × cos/const, plus width 2048 × 4 rates; 17 readings per run | 64 | 3.9 | 30 runs, 2.8 h |

Total: 406 runs, about 27 A4000 card-hours (rough; cost model in the docstring of make_grids.py).

Notes:
- Window rate in grid 1 is also the rate before the window (steps 0 to 20%); `train.py` has no separate pre-window multiplier.
- Grid 2 rows also carry the fact window, so they add width × depth runs to forgetting-curve and repeat-retention.
- Grid 2's lowest rate (0.002) may not bracket the best rate at width 1024; check the curve after the first pass and add 0.0014 if the bottom is at the edge.
