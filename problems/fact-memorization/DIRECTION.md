# Direction: how many repeats a fact needs

**Question.** How does the loss on a fact change with the number of times k it was seen during training, and how do model size, number of facts, learning rate, steps and optimizer move that curve?

**Why it is promising.** 260 runs and 2,232 rows with two optimizers (Muon and Adam) and a wide range of fact
counts (180 to 18,410). The published log-linear baseline (Kandpal et al. 2023) scores 4.19 bits; our S-curve
scores 2.60; the floor is 1.10. The curve has a clear shape (flat for rare facts, falling for frequent ones), and
the capacity question (bits per parameter, Allen-Zhu and Li 2024) can be asked directly of these runs.
Weaker than forgetting-curve: fewer runs, a higher floor (the fact draw counts as noise), and 8 widths.

**Current best.** ★ [sigmoid_k](formulas/sigmoid_k.py), 9 constants, score 1 = 2.6008, worst width 256 (3.37).
**Floor.** 1.10. **Published baseline.** [kandpal_loglinear](formulas/kandpal_loglinear.py), 4.1928.

## Slice map

Held-out RMSE when each value of a column is left out in turn (`tools/novelty_check.py`, 2026-11-27).

| formula | width (score 1) | layers | heads | hidden | batch | steps | tokens | peak | mlr | opt | k_max | k_rep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean | 6.5566 | 6.6314 | 6.4461 | 6.5594 | 7.9744 | 6.4124 | 6.7560 | 6.5883 | 6.6010 | 6.5701 | 4.6086 | 6.8712 |
| kandpal_loglinear | 4.1928 | 4.2722 | 4.3773 | 4.4295 | 5.3417 | 4.0540 | 4.7857 | 3.8634 | 4.2448 | 4.2573 | 3.6798 | 4.0107 |
| sigmoid_k ★ | 2.6008 | 2.4950 | 2.5394 | 2.6080 | 3.3289 | 2.9530 | 3.0862 | 2.5611 | 3.2382 | **10.1215** | 2.2751 | 2.4954 |

Weak spots: the optimizer slice (a Muon on/off flag cannot carry over to an optimizer it never saw; read this
column as "fit on one optimizer, predict the other"), the learning rate (mlr 3.24; sigmoid_k has no learning-rate
term), batch (3.33) and steps (2.95).

## Open tasks

Every task is a question of the form "how does T change with K?". Each one ends in a result, whatever the answer:
(a) a measured map, a plot of T against K with the other settings held or binned; (b) a fitted formula where one fits,
scored with `core/score.py`; (c) where it breaks (the slice or range with the largest error); (d) a comparison with the
published claim in [known/](known/README.md). "No relation", measured well, is a result too.

Measured so far (mean bits on a fact by k, all runs): k=1 16.23, 2 14.48, 4 12.61, 8 10.47, 16 7.44, 32 5.25, 64 3.70, 128 2.13, 256 1.42.
The curve is S-shaped in ln k (sigmoid 2.60 vs log-linear 4.19).

| # | question | result to report | expected payoff |
|---|---|---|---|
| 1 | How does the middle of the S-curve (the k where a fact flips from unknown to known) move with the learning rate and the batch? Use ln peak (the Adam-part rate, set in every run); `mlr` is the Muon-part rate and is fixed in the Adam runs, so its slice repeats the optimizer slice. | middle k vs learning rate, per batch; formula; peak and batch slices | First check (5-minute test, 2026-11-27): ln peak in the middle plus steepness from ln facts and ln parameters, 12 constants, score 1 2.4751 vs ★ 2.6008 (passes the 0.005-per-constant rule); mlr slice 3.14, batch 3.34 still open |
| 2 | Is k the right count of exposures, or tokens or learning-rate sum? A fact seen k times over T steps at learning rate eta gets a clock like k × mean(lr), the same clock that explains forgetting. | bits vs k and vs k × mean(lr); formula; steps slice | one clock for memorization and forgetting; steps slice from 2.95 down |
| 3 | How does stored knowledge change with the number of parameters, and does it saturate? Stored bits = n_facts × (bits(k=1) - fact_bits) per non-embedding parameter. Measured now: median 0.004, max 0.181 bits per parameter, far below Allen-Zhu and Li's 2; these runs are not at capacity. | stored bits vs parameters per number of facts; where it saturates, if it does; Allen-Zhu's 2 and Morris's 3.6 | a direct test of a published constant |
| 4 | How many fewer repeats does Muon need than Adam? Replace the Muon flag with a factor on k. | bits vs k for Muon and Adam at the same size; "Muon needs x times fewer repeats" | opt slice from 10.1 to near 3-4 |
| 5 | How does the steepness of the S-curve change with model size? | steepness vs width; formula; worst group (width 256) | worst group under 3.0 |
| 6 | How does the curve change with depth at fixed width? | bits vs k per depth (after grid 3) | a measured relation or "no relation" |

Runs that would fill the gaps (not run): [grids/repeats-width-depth](../../grids/repeats-width-depth/) (widths 64-1024 × depths 2-12 × 360/1440/5760 facts) for tasks 3, 5 and 6; see [SETUPS-SURVEY.md](../../SETUPS-SURVEY.md).
