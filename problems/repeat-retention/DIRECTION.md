# Direction: repeats against forgetting

**Question.** How does the knowledge a fact gains from being seen k times (over a fact seen once) change with k, and how much of that gain survives the training that comes after, as width, learning rate, weight decay and window position change?

**Why it is promising.** 1,283 runs and 8,981 rows over 17 widths. The question joins two laws that are usually
studied apart: how repeats build knowledge (log-linear, Carlini et al. 2022) and how later training removes it
(the learning-rate clock of the forgetting problem). The published log-linear law scores 2.80 bits, barely better
than a constant (3.31), because it has no forgetting term; retain_clock scores 1.37; the floor is 0.167. Even a
formula that halves today's error is still 4 times the floor.

**Current best.** ★ [retain_clock](formulas/retain_clock.py), 13 constants, score 1 = 1.3670, worst width 2048 (3.07).
**Floor.** 0.167. **Published baseline.** [carlini_loglinear](formulas/carlini_loglinear.py), 2.7953.

## Slice map

Held-out RMSE when each value of a column is left out in turn (`tools/novelty_check.py`, 2026-11-27).

| formula | width (score 1) | layers | heads | seq | steps | sched | wd | min_lr_frac | warmup | decay | momentum | window | n_after | k_rep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean | 3.3136 | 3.0381 | 4.2702 | 2.1098 | 2.3302 | 2.1677 | 2.6864 | 2.2118 | 1.4161 | 1.8808 | 2.0507 | 5.7527 | 4.1332 | 2.8610 |
| carlini_loglinear | 2.7953 | 2.4886 | 3.5613 | 1.4876 | 1.7331 | 2.4148 | 2.2150 | 1.8529 | 1.5286 | 2.0209 | 0.9762 | 5.0617 | 3.4847 | 2.1847 |
| retain_clock ★ | 1.3671 | 1.1877 | 1.6765 | 1.2802 | 1.2145 | 1.4051 | 1.1976 | 1.0959 | 0.7172 | 0.7832 | 1.0584 | **6.1456** | 1.6415 | 1.1805 |

Weak spots: the window slice (6.15: the linear `fwhi` term cannot carry over from window A to B, the same failure
as in forgetting-curve), wide models (width 2048, 3.07; heads 1.68) and long runs (n_after 1.64).

## Open tasks

Every task is a question of the form "how does T change with K?". Each one ends in a result, whatever the answer:
(a) a measured map, a plot of T against K with the other settings held or binned; (b) a fitted formula where one fits,
scored with `core/score.py`; (c) where it breaks (the slice or range with the largest error); (d) a comparison with the
published claim in [known/](known/README.md). "No relation", measured well, is a result too.

Measured so far (mean gain in bits by k, all runs): k=2 -1.39, 4 -0.18, 8 -0.10, 16 0.21, 32 2.06, 64 2.66, 128 3.41.
The gain is not log-linear in k: it is near zero or negative up to k = 16 and rises after.

| # | question | result to report | expected payoff |
|---|---|---|---|
| 1 | How does the speed of forgetting change with k? Facts seen more often may forget more slowly (Chang et al. 2024). Put `ln k` into the onset z, so the clock starts later for frequent facts. | kept-gain vs learning-rate sum after the window, one curve per k; formula; "each doubling of k delays forgetting by x units of learning-rate sum" or "no relation" | score 1 down by 0.1-0.3 bits |
| 2 | How does the gain depend on where the window sits? Replace `fwhi` with a term that carries over between windows (share of training left after the window, or the learning rate at the window end). | gain vs k for window A and B; formula; window slice | window slice from 6.1 to near 1.5. First check (5-minute test, 2026-11-27): ln k in the onset and no `fwhi` term, 13 constants, window slice 2.09, score 1 1.3719 (★ 1.3670) |
| 3 | How does the largest gain change with model size: does it saturate? A fact cannot gain more than its loss at k = 1; try `amp = A * (1 - k^-beta)` or a cap in parameters. | gain at k = 128 vs parameters; formula; where it stops rising | width 2048 and heads slices down; a bounded law |
| 4 | How does the gain per doubling of k change with width? The `ln(width) * ln k` term lowered score 1 from 1.57 to 1.37; find the form (power of parameters, or a cap at small widths). | slope of gain vs ln k per width; formula; worst group | worst group under 2.0 bits |
| 5 | How does the gain at small k depend on which facts were drawn? Each k has its own facts; at k = 2 the gain is -1.4 bits on average. An offset per k costs 7 constants; test a smooth offset in ln k. | gain vs k at k ≤ 16; a smooth form or a measured "fact-set noise" bound | small k rows (half the rows are below 0) |
| 6 | Does one forgetting clock explain both this problem and forgetting-curve? Fit both with shared clock constants and report the loss in score. | score with shared vs separate clocks | evidence that one clock explains both questions |
| 7 | How does the gain change with depth at fixed width? | gain vs layers at widths 24-128 and, after grid 2, at widths 64-1024 | a measured relation or "no relation" |

Runs that would fill the gaps (not run): [grids/lr-width-depth](../../grids/lr-width-depth/) (width × depth × learning rate, each run carries the 64 facts at k = 1-128) for tasks 3, 4 and 7, and [grids/window-lr](../../grids/window-lr/) for tasks 1-2; see [SETUPS-SURVEY.md](../../SETUPS-SURVEY.md).
