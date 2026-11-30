# lr-curve: the whole loss-vs-learning-rate curve (not built yet)

**Question: how does final validation loss change with the peak learning rate, and how does that curve
move with width, depth and steps?** A formula sees width, layers, steps, batch, seq, the schedule and the
peak learning rate, and predicts final `val_loss` at every learning rate of a sweep. The best-lr task asks
for one number per sweep (the best rate); this asks for the whole curve: its floor, where its bottom
sits, how steep its sides are, and how all three move with model size.

Score 1 = mean held-out RMSE per group, grouped by width (`core/score.py`, same rule as final-loss), so a
formula must predict the curve at a width it never saw.

**Status (2026-11-27): too few sweeps, so the folder name starts with `_` and `tools/check.py` skips it.**
The rule is at least 30 sweeps with 5+ learning rates each.

| source | sweeps with 5+ learning rates | widths | layers | steps |
|---|---|---|---|---|
| final-loss runs (Hugging Face table, 2026-11-26) | 9 (13 in the 2026-11-27 table, see below) | 64 | 3 | 1024 |
| + grid 2 so far (96 of 160 runs, 12 complete sweeps) | 21 | 64, 128, 256, 512 | 2, 3, 4, 8, 12 | 1024 |
| + grid 2 complete (8 more sweeps: 64x2, 64x4, 128x2, 512x12, 1024x2/4/8/12) | 29 expected | 64-1024 | 2-12 | 1024 |
| with 4+ learning rates instead (final-loss runs only) | 73 (77 in the 2026-11-27 table) | 64, 128 | 3, 6 | 512-4096 |

Grid 2 is `grids/lr-width-depth` on the local new-setups branch (tags `tlfg2_w{width}_L{layers}_p{lr}`, 8 rates from
0.002 to 0.0226, cosine, decay 0.5, 1024 steps, batch 64, seq 64). Its rows pass `select()` unchanged (protocol `lf`).
Steps is fixed at 1024 in every sweep with 5+ rates, so steps cannot be held out yet; only width and depth
(3+ values each) can. With 4+ rates, steps has 4 values (512-4096) but width and depth have 2 each.

Recount on 2026-12-01 with `build.py --dry` on the 2026-11-27 run table: 112 runs in 13 sweeps with 5+ rates
(widths 32: 1, 64: 9, 96: 3; all 3 layers and 1024 steps; batch 16-64, seq 64-1024), and 385 runs in 77 sweeps
with 4+ rates (widths 32-128, layers 3 and 6, steps 512-4096). The grid 2 rows above were counted on top of the
9-sweep table, so the preview scores below are on that older set.

## Build

```
python3 problems/_lr-curve/build.py --dry      # counts per knob, noise floor, READY / TOO FEW
python3 problems/_lr-curve/build.py            # writes data/llm.jsonl.gz from data/llm/runs.jsonl.gz
python3 problems/_lr-curve/build.py --table T  # preview from a local run table with the same columns
python3 problems/_lr-curve/build.py --min-lrs 4
```

Rerun it once grid 2 is finished and its rows are in the Hugging Face table. At 30+ sweeps it prints
READY and the commands that rename the folder to `problems/lr-curve`, record the four scores and
rebuild the leaderboard. Data: one row per run, 4 KB for the 185 preview runs (limit 3 MB).

Tested range: widths 64-512 (1024 once grid 2 finishes), 2-12 layers, 1024 steps, peak learning rate
0.002-0.0226 on grid 2 and 0.0022-0.032 on the width-64 sweeps, cosine schedule, Muon, 1,024-token vocabulary, small scale.

## Noise floor

`FLOOR = 0.0019` in problem.py is the final-loss floor: the same trainer and the same eval set, pooled SD over 36
repeated settings. No setting in the current lr-curve rows was run twice, so `build.py` cannot measure its own
floor yet. With 4+ rates it finds 13 repeated settings and a floor of 0.0031. It prints the measured floor on
every build; replace `FLOOR` with it once 10+ settings repeat.

## Baselines

Preview scores on 185 rows (21 sweeps, 4 widths: final-loss runs plus the 96 grid 2 rows so far). Not
recorded in scores.jsonl; `build.py` prints the record commands once the data is final.

| formula | constants | preview score 1 | worst width | idea |
|---|---|---|---|---|
| [mean.py](formulas/mean.py) | 1 | 0.1919 | 0.2472 (64) | training-set mean |
| [log_lr_parabola.py](formulas/log_lr_parabola.py) | 10 | 0.0851 | 0.1530 (64) | parabola in ln lr per sweep; floor, center and steepness linear in log width, log layers, log tokens |
| [final_loss_star.py](formulas/final_loss_star.py) | 12 | 2.9322 | 11.63 (64) | final-loss ★ (`lr_area.py`) refit here: Chinchilla plus a quadratic bowl in the log mean learning rate |
| [convex_dominance.py](formulas/convex_dominance.py) | 7 | 0.0605 | 0.1022 (64) | Bu et al. 2026: L* + q1²/(T·η) + η·q2², with L*, q1, q2 power laws in model size |

The final-loss ★ already has a quadratic learning-rate penalty (its bowl term), so it is used unchanged.
It breaks when width 64 is held out: fit on widths 128-512 only, its size and data exponents are free
(steps and min_lr_frac are constant here), and the extrapolation to the smallest width runs away.
The published form with 7 constants beats the 10-constant parabola: in these sweeps the curve is not
symmetric in ln lr. Its high-rate side rises linearly in η, and its low-rate side as 1/η.

## Gate 0: is predicting the full curve published?

Partly. Quadratic or convex fits of loss against learning rate exist, but each is fit per setting or used
only to place the best rate; none of the papers below scores the whole curve at a held-out model size.

| paper | what it fits | full curve at a held-out size? |
|---|---|---|
| Bu et al. 2026, "Convex Dominance in Deep Learning I: A Scaling Law of Loss and Learning Rate" (arXiv 2602.07145) | L(η, T) ≲ L* + q1²/(T η) + η q2²; best η = q1/q2 / √T | no: curve fit per setting, held-out check on the transferred best rate (70x model size) |
| Ajroldi et al. 2026, "Deriving Scaling Laws for OpenEuroLLM Models: Learning Rate, Batch Size and Loss" (arXiv 2608.28308) | L = β0 + β1 η + β2 η² + β3 b + β4 b² + β5 η b per (N, D); η* = 0.371 N^-0.417 D^0.086 | no: best rate checked on a held-out 1.7B model |
| Ferbach et al. 2026, "Logarithmic-time Schedules for Scaling Language Models with Momentum" (arXiv 2602.05298) | best rate γ*(P) = a (b + P)^-d | no: best rate only |
| Wortsman et al. 2024, "Small-scale proxies for large-scale Transformer training instabilities" (ICLR) | LR sensitivity: mean gap to the best loss over a 3-decade lr sweep; grows with size, faster with depth than width | no: one summary number per sweep |
| Tissue et al. 2024, "Scaling Law with Learning Rate Annealing" (arXiv 2408.11029) and Luo et al. 2025, "A Multi-Power Law for Loss Curve Prediction Across Learning Rate Schedules" (arXiv 2503.12811) | loss over training steps for any schedule | no: the curve over steps, not over the peak rate |

Open part: one formula for the whole curve, scored at widths and depths it never saw, with Muon. The
Wortsman claim that depth sharpens the curve faster than width is testable here once grid 2 finishes.
