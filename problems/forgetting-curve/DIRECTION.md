# Direction: the whole forgetting curve

**Question.** How does the share of facts a model still knows change with the time since it last saw them, and how do the learning rate, weight decay, width, depth, batch and window position move that curve?

**Why it is promising.** 1,283 runs and 10,264 rows, the largest problem in this repository, over 17 widths
(24 to 2048). The target is clean: two runs with the same settings agree to 0.0043. The published baseline
(Chang et al. 2024, power law in steps) scores 0.1588, our best simple formula 0.0612: both are far above the
floor, so a formula that halves the error is still 7 times the floor. The end-of-training problem
([forgetting](../forgetting/)) already showed that the learning-rate sum is the forgetting clock; this problem
asks whether that clock also gives the shape of the curve, and it adds 900 runs the end-only problem never saw.

**Current best.** ★ [clock_zb](formulas/clock_zb.py), 12 constants, score 1 = 0.0612, worst width 2048 (0.1010).
**Floor.** 0.0043. **Published baseline.** [chang_power](formulas/chang_power.py), 0.1588.

## Slice map

Held-out RMSE when each value of a column is left out in turn (`tools/novelty_check.py`, 2026-11-27).
Lower is better; a high number marks where the formula does not carry over.

| formula | width (score 1) | layers | heads | seq | steps | sched | wd | min_lr_frac | warmup | decay | momentum | window | n_after | frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean | 0.2077 | 0.1889 | 0.2534 | 0.1411 | 0.1455 | 0.1825 | 0.1940 | 0.1666 | 0.1376 | 0.1722 | 0.1116 | 0.4037 | 0.2741 | 0.1900 |
| chang_power | 0.1588 | 0.1341 | 0.2044 | 0.0879 | 0.1540 | 0.1366 | 0.1567 | 0.1079 | 0.1013 | 0.1403 | 0.0224 | 0.3321 | 0.2560 | 0.1467 |
| lr_clock | 0.1297 | 0.1049 | 0.1661 | 0.1234 | 0.1537 | 0.0869 | 0.1250 | 0.0967 | 0.0969 | 0.1015 | 0.0379 | 0.2461 | 0.2013 | 0.1291 |
| clock_z | 0.0765 | 0.0653 | 0.0979 | 0.0715 | 0.0747 | 0.0609 | 0.0926 | 0.0516 | 0.0539 | 0.0423 | 0.0241 | 0.1189 | 0.0915 | 0.0646 |
| clock_zb ★ | 0.0612 | 0.0543 | 0.0767 | 0.0504 | 0.0691 | 0.0536 | 0.0915 | 0.0434 | 0.0442 | 0.0370 | 0.0270 | **0.5649** | 0.0718 | 0.0535 |

Weak spots: window position (clock_zb breaks when window B is held out, because its `fwhi` term is linear and
never saw B in training), weight decay (0.09 for every formula), heads and steps.

## Open tasks

Every task is a question of the form "how does T change with K?". Each one ends in a result, whatever the answer:
(a) a measured map, a plot of T against K with the other settings held or binned; (b) a fitted formula where one fits,
scored with `core/score.py`; (c) where it breaks (the slice or range with the largest error); (d) a comparison with the
published claim in [known/](known/README.md). "No relation", measured well, is a result too.

| # | question | result to report | expected payoff |
|---|---|---|---|
| 1 | How does forgetting depend on where the window sits (window A at 20-45% vs B at 45-70%)? Try the share of training left after the window, the learning-rate sum before the window, or the tokens seen before the facts in place of the linear `fwhi`. | map of kept vs S_now for A and B; formula; window slice | window slice from 0.56 to near 0.1 or lower; passes gate 1B (fixes a slice) |
| 2 | How does weight decay change the forgetting clock? Compare `wd` in the onset with a cumulative term such as `sum(lr * wd)` inside the clock (Bordt et al.). First check (5-minute test, 2026-11-27): `wd * S_now` in the clock, no extra constant, gave 0.0595 vs 0.0612. | map of kept vs S_now per wd (0, 0.1, 0.3, 1.0); formula; wd slice; Bordt bound | wd slice 0.09 to about 0.05 |
| 3 | How does the steepness of the curve change with width and run length? Adding `ln t_now` alone gave 0.0752 vs 0.0765 on clock_z, so a second clock in steps adds little; the steepness is untested. | slope of logit(kept) vs ln S_now per width and steps; formula; frac slice | score 1 down by 0.005-0.01 |
| 4 | How does batch size change forgetting at a fixed learning-rate sum? Test `S_now * batch * seq` (tokens times learning rate) against ln(batch) in the onset. | map of kept vs S_now per batch; formula; batch slice; Chang's batch claim | one constant fewer; claim "forgetting runs on tokens times learning rate" or its rejection |
| 5 | How does kept at fixed S_now change with width, and does it flatten? The fitted clock_zb says wider keeps more and the rise stops near width 1,200 (z terms -0.355 ln w + 0.113 ln² w, w in units of 256). Width 2048 is the worst group (0.101) with 5 runs. | map of kept at fixed S_now vs width; formula; worst group; Tirumala's claim | worst group under 0.07 |
| 6 | How does depth change forgetting at fixed width? The clock_zb depth coefficient is 0.004, so depth has no visible effect here. | map of kept vs layers (1-12) at widths 24-128, where all depths exist; a measured "no relation" or the range where it fails | a clean "no relation" result, rare in this literature |

The step count and the learning-rate sum differ most in runs with a long decay (cos, wsd with min_lr_frac 0),
so a slice table by `sched` is the place to show which clock is right.

Runs that would fill the gaps (not run): [grids/window-lr](../../grids/window-lr/) for task 1-2 (window rate vs rate after it) and [grids/forgetting-over-time](../../grids/forgetting-over-time/) for task 5 (widths and rates the frozen runs miss); see [SETUPS-SURVEY.md](../../SETUPS-SURVEY.md).
