# Survey of new problem setups (2026-11-27)

Every candidate below uses only runs we already have (data/llm/*.jsonl.gz on Hugging Face). Nothing new was trained.
"Floor" is the spread between runs with the same visible settings. "sd" is the spread of the target over all rows; a constant prediction scores about sd.

| candidate | runs (rows) | what the formula predicts | sd | floor | published baseline | gap from baseline to floor | verdict |
|---|---|---|---|---|---|---|---|
| forgetting-curve | 1,283 public runs, 8 readings each (10,264 rows) | share of fact knowledge kept at any step after the fact window, not only at the end | 0.188 | 0.0043 (384 setting-and-reading groups of identical runs) | Chang et al. 2024 power law in steps since the facts, arXiv:2406.11813: 0.1588 | 37x the floor; our clock_zb 0.0612 | BUILT: problems/forgetting-curve |
| fact-memorization | 260 runs, 8-9 repeat counts each (2,232 rows) | loss in bits on a fact seen k times, from model size, steps, number of facts and optimizer | 6.51 bits | 1.10 bits (135 groups with the same visible settings; the fact draw counts as noise) | Kandpal et al. 2023 log-linear in document count, arXiv:2211.08411: 4.19 | 3.8x the floor; our sigmoid_k 2.60 | BUILT: problems/fact-memorization |
| schedule-gain | 11,015 branched runs in 1,089 worlds | loss change from switching the learning-rate schedule after step 20, against the constant-rate run of the same world | 0.178 | 0.092, not trusted: the cross-round pairs used for it have different base learning rates, and some runs in one world report identical losses | Tissue et al. 2024 annealing law, arXiv:2408.11029 (in-sample 0.174) | under 2x the floor | DROPPED: floor not measurable from these runs |
| facts-by-repeat (built as repeat-retention) | 1,283 lf runs x 7 repeat counts (8,981 rows) | end-of-training gain in bits for facts seen k = 2-128 times over facts seen once, after forgetting | 2.84 bits | 0.167 bits (336 groups of identical runs) | Carlini et al. 2022 log-linear in duplicates, arXiv:2202.07646: 2.80 | 17x the floor; our retain_clock 1.37 | BUILT: problems/repeat-retention |
| best learning rate per width | 24 bracketed sweeps | learning rate with the lowest loss for a width | - | - | muP / Everett et al. 2024 | - | drop: 24 points is too few |
| MoE load balance (other_searches) | about 1,900 rows at 150 steps | load_cv of the router | - | - | none that scores load_cv | - | drop: no published law, short runs |
| other_searches idea flags | categorical flags at 150 steps | loss for each idea | - | - | none | - | drop: switches, not numbers a formula can use |

Ranking: forgetting-curve (largest, cleanest), repeat-retention (same runs, a second target, published law barely beats a constant), fact-memorization (smaller, higher floor, two optimizers).

Side finding: the existing `forgetting` problem has 375 runs. The same filter as forgetting-curve keeps 1,283 public runs, so about 900 more could join it.

## Each setup as a question, the knob ranges the runs miss, and the grid that fills them

Each setup asks "how does target T change with knob K?". Counts below are runs in the frozen data (2026-11-27).
The grids are job files in [grids/](grids/README.md), written but not run; cost uses the model in `grids/make_grids.py`
(A4000 card-hours; Mac part = runs that fit the Mac, each process under 2 GB, under 20 min).

**forgetting-curve: how does the share of facts kept change with the time since they were seen, and with learning rate, weight decay, width and depth?**

| knob | what the runs have | what is missing |
|---|---|---|
| width | 17 widths, 24-2048; 471 runs at 64, 200 at 128 | widths 80, 448, 2048 have 5-7 runs; 768 has one depth (10) |
| learning rate | 60 rates at width 64, 13-27 at widths 128-768 | widths 24, 40, 56 one rate each; 1024 five; 2048 two |
| depth | 1-12 at widths 24-128 | widths 192-2048 have 1-4 depths each; no width with depths 2/4/8/12 all at several rates |
| steps | 1,053 runs at 1024 steps | 512-4096 have 71-81 runs each; 8192 and 16384 one each |
| weight decay | 0 (1,079), 0.1 (134), 0.3 (46), 1.0 (24) | wd > 0 rare and spread over settings |
| learning rate during vs after the window | always tied (same schedule) | no run varies the window rate apart from the rate after |

Grids: [window-lr](grids/window-lr/) (window rate × rate after × widths 64-1024, 128 runs, 3.4 card-h, Mac 48 runs / 9.4 h)
and [forgetting-over-time](grids/forgetting-over-time/) (widths 32/48/96/192/768/1024/2048 × 5 rates × cos/const, 64 runs, 3.9 card-h, Mac 30 runs / 2.8 h).
Not gridded yet: weight decay 0.1-1.0 at several widths (about 5 widths × 4 wd × 2 rates = 40 runs, about 1-2 card-h).

**repeat-retention: how does the knowledge bought by k repeats, and the share of it that survives later training, change with k, width and depth?**

Same runs as forgetting-curve, so the same gaps. The width × depth gap matters most here (task 4 and 7 in its DIRECTION.md).
Grid: [lr-width-depth](grids/lr-width-depth/) (widths 64-1024 × depths 2/4/8/12 × 8 rates, cos, 1024 steps; every run carries the 64 facts at k = 1-128):
160 runs, 10.7 card-h, Mac 24 runs / 3.4 h. The same grid answers "how does the best learning rate change with width and depth under Muon?" on final loss.

**fact-memorization: how does the loss on a fact change with how often it was seen, and with model size, number of facts and optimizer?**

| knob | what the runs have | what is missing |
|---|---|---|
| width | 8 widths, 64-512 | nothing above 512; 160 and 512 have 6-9 runs |
| depth | 2-12, but each width has its own depths (384 only 7/8/12) | no width with depths 2/4/8/12 at the same facts |
| number of facts | 18 values, 180-18,410, 117 runs at 180 | few runs at 5,760+ facts; no run near capacity (max 0.18 bits per parameter) |
| learning rate | 9 rates, 0.0005-0.016 | rate and optimizer tangled (Adam and Muon at different rates) |
| batch, weight decay | batch 16 (235) or 64; wd 0 only | no weight decay at all |

Grid: [repeats-width-depth](grids/repeats-width-depth/) (widths 64-1024 × depths 2-12 × 360/1440/5760 facts, 4000 steps, Muon): 54 runs, 9.2 card-h, no Mac part (each run over 20 min on CPU).
Not gridded yet: a capacity sweep (facts × width until stored bits per parameter flattens; roughly 4 widths × 4 fact counts at 16,000 steps, about 10-20 card-h) and a Muon vs Adam pair at matched rates.

All four grids: 406 runs, about 27 A4000 card-hours.
