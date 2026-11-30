AI draft, not checked by a person.

# The forgetting curve is a hyperbola in two learning-rate sums

**Question.** A model sees 64 facts inside one window of training and never again. How does the share it still
knows fall over time, and how does that depend on width and learning rate?

**Answer.**

```text
kept = bound * S_pre / (S_pre + c * S_now)

S_now = sum of the learning rate from the end of the fact window to now
S_pre = sum of the learning rate from step 0 to the end of the fact window
bound = exp(-wd * S_now)      (Bordt et al. 2025, no fitted constant)
c     = (batch/64)^-0.25 * exp(0.66 * wd) * max( 9.1 * (width/256)^-0.71 ,  13.4 * (mean_lr/0.008)^0.46 )
mean_lr = S_now / steps since the facts
```

Half of the facts are gone when `S_now = S_pre / c`. Example: constant learning rate, facts end at 45% of the
run, c = 10. Half is forgotten 4.5% of the run later.

The peak learning rate, the number of steps and the window position have no term of their own. They cancel in
`S_now / S_pre`. The curve shape has no fitted constant: a free steepness fits to 1.01.

## Scores

Problem `forgetting-curve` (1,283 runs, 8 readings each, 10,264 rows, widths held out in turn). Score 1 is the
mean held-out RMSE per width, in shares of the facts kept. The floor is 0.0043.

| Formula | Constants | Score 1 | Worst width | Window held out | Weight decay held out |
|---|---|---|---|---|---|
| [two_limits.py](two_limits.py) (this draft) | 6 | **0.0526** | 0.0765 | 0.0600 | 0.0635 |
| [ratio_clock.py](ratio_clock.py) (this draft, c from width, weight decay and batch only) | 5 | 0.0624 | 0.1288 | 0.0711 | 0.0687 |
| clock_zb.py (best on the problem's leaderboard) | 12 | 0.0612 | 0.1010 | above 0.5 | 0.0865 |
| clock_z.py | 10 | 0.0765 | 0.1637 | | |
| chang_power.py (published power law in steps) | 2 | 0.1588 | 0.2817 | | |
| mean.py | 1 | 0.2077 | 0.3320 | | |

The sixth constant lowers score 1 by 0.0098, above the 0.005 a constant must earn.

## The measured map

![Measured forgetting constant by width and peak learning rate](figures/map.svg)

Measured ln c, runs with weight decay 0 and batch 64, median over runs (number of runs in brackets):

| Width | Peak 0.004 | Peak 0.008 | Peak 0.016 | Peak 0.032 |
|---|---|---|---|---|
| 24 | | 3.57 (18) | | |
| 32 | | 3.61 (28) | | |
| 48 | 3.21 (3) | 3.20 (28) | 3.10 (5) | |
| 64 | 3.22 (46) | 3.15 (84) | 3.19 (45) | 3.21 (23) |
| 128 | 2.59 (29) | 2.71 (30) | 2.70 (28) | 2.76 (17) |
| 256 | 2.21 (16) | 2.23 (19) | 2.55 (16) | |
| 384 | 1.82 (14) | 2.26 (14) | 2.70 (8) | |
| 512 | 1.90 (10) | 2.35 (19) | 2.80 (8) | |
| 1024 | 2.11 (3) | 2.47 (6) | | |
| 2048 | | 2.56 (3) | | |

Two regimes. Up to width 128 the learning rate changes nothing (width 64: 3.15 to 3.22 over an 8 times range of
peak) and a wider model forgets slower. From width 384 the width changes nothing and each doubling of the
learning rate adds about 0.45 to ln c. The `max` in the formula is these two regimes.

## Against published claims

- **Chang et al. 2024 (arXiv:2406.11813): power law in steps since the facts.** The shape family holds, the clock
  and the constants do not. With steps as the clock the score is 0.1588. With the learning-rate sum the exponent is
  1 and the time constant is `S_pre / c`, so it grows with the training done before the facts. Replacing
  `S_now / S_pre` by the ratio of step counts gives 0.0995 against 0.0624.
- **Bordt et al. 2025 (arXiv:2410.03249): kept is at most the cumulative weight decay.** Used as the factor
  `bound`. It costs no constant and lowers the error on held-out weight decay values from 0.0956 to 0.0687.
- **Tirumala et al. 2022 (arXiv:2205.10770): larger models forget less.** True here up to about width 256. Above
  that, c depends on the learning rate and not on width.
- **Mirzadeh et al. 2022 (arXiv:2110.11526): wider networks forget less.** Same result as the Tirumala row.

**The learning-rate sum as a clock is published. The fitted curve for facts is not.** Three papers use the
clock, and the formula here differs from each. Bergsma et al. 2026 (arXiv:2509.25380, appendix J.5) derive that
a batch is eroded by the integral of learning rate times curvature over the rest of training, then replace the
integral by a fitted power of the training fraction, and measure the loss of ordinary text at the end of
training under weight decay. Here the sum itself is the clock, the target is recall of facts at every reading,
and it holds with weight decay 0. Tissue et al. 2024 (arXiv:2408.11029) predict the training loss at every
step from the learning-rate sum since step 0 plus an annealing term. Here the target is recall, and the sum is
split at the facts: only the ratio of the part after them to the part before them enters. Feng et al. 2026
(arXiv:2601.03938) count time as accumulated update size to decide when to replay data in fine-tuning and fit
no curve. Under Muon the update size is the learning rate, so their clock is `S_now`. Here `S_now` is divided
by `S_pre`, the curve is fitted, and its one constant is given as a function of width and learning rate. None
of the three has `S_pre`, the hyperbola, or the two regimes. The source of this check is the direction-tree
literature file for question 2 (searched 2026-11-27).

## Why wide models stay the worst groups

Widths 384 to 2048 score 0.06 to 0.08, widths up to 128 score 0.03 to 0.06. Four measured causes, largest first:

| Cause | Wide (384 and up, 181 runs) | Narrow (128 and down, 1,007 runs) |
|---|---|---|
| Error in shares kept | 0.065 | 0.043 |
| The same error in ln c | 0.36 | 0.32 |
| Mean share kept | 0.41 | 0.18 |
| Runs that rise more than 0.03 after their lowest reading | 14% to 50% per width | 0% to 12% per width |
| Error of the best curve that only falls, fitted per run | 0.011 | 0.004 |

1. **Wide models keep more, so the same miss costs more.** The formula misses c by almost the same factor in
   both groups (0.36 against 0.32 in ln c). A wide run sits near 0.4 kept, where the curve is steep. A narrow run
   sits near 0.1 to 0.2, where it is flat. The same miss in c moves kept 1.45 times more for the wide run, and
   0.043 x 1.45 = 0.063.
2. **Refitting does not help.** With the six constants fitted on the wide runs alone the wide error is 0.061,
   against 0.065. The constants are not the problem.
3. **Wide models get some facts back while the learning rate decays.** In 64 of 181 wide runs kept rises by more
   than 0.03 after its lowest reading, mostly from the middle of the remaining steps. With a constant learning
   rate it happens in 0 of 28 wide runs. The formula can only fall. This sets a floor of 0.011 for the wide group.
4. **Mixed run types.** 56 of the 181 wide runs have sequence length 256 or come from the randomly drawn settings.
   They forget slower than predicted (error 0.072, mean miss 0.037). The other 125 score 0.061.

The first reading is the worst one for wide models: the formula says 0.669 kept, the runs show 0.705.

**No term without a new constant fixes it.** Tried on the learning-rate limit and the batch term, score 1 against
0.0526:

| Change | Score 1 | Worst width | 1024 | 2048 |
|---|---|---|---|---|
| none ([two_limits.py](two_limits.py)) | 0.0526 | 0.0765 | 0.0670 | 0.0765 |
| learning-rate limit times width^0.25 ([two_limits_wide.py](two_limits_wide.py)) | 0.0509 | 0.0785 | 0.0602 | 0.0574 |
| learning-rate limit times width^0.5 | 0.0510 | 0.0783 | 0.0568 | 0.0557 |
| learning-rate limit times width | 0.0540 | 0.0945 | 0.0616 | 0.0945 |
| tokens per step in place of batch size | 0.0602 | 0.0893 | 0.0711 | 0.0773 |
| batch term on the width limit only | 0.0568 | 0.1053 | 0.0921 | 0.1053 |
| batch term on the learning-rate limit only | 0.0585 | 0.0828 | 0.0631 | 0.0698 |
| first steps after the facts count less (momentum lag of 10 steps) | 0.0540 | 0.0779 | 0.0642 | 0.0734 |

The width power lowers widths 1024 and 2048 and leaves 384 to 768 where they were. Fitted as a seventh constant
it comes out at 0.11 and gives 0.0517, a gain of 0.0009. It is not adopted. A sequence-length term as a seventh
constant fits to -0.01 and gives 0.0525.

## Fresh-run test (grid 4)

Grid 4 (`grids/forgetting-over-time` on the new-setups branch, 64 runs) has widths 32, 48, 96, 192, 768, 1024 and 2048 at peaks 0.002 to
0.032 with cosine and constant schedules. Predictions for all 64 runs were written before any result was read:

- [results/grid4_predictions.json](results/grid4_predictions.json): two_limits, ratio_clock, clock_zb, chang_power.
  Committed 2026-11-27, commit 6c3b541.
- [results/grid4_predictions_wide.json](results/grid4_predictions_wide.json): two_limits_wide. It predicts 0.010
  to 0.032 less kept than two_limits at widths 768 to 2048 and the same below width 96. Grid 4 has 24 runs at
  those three widths, so it decides whether c still rises with width above 512.

Status (2026-12-01): not scored. 30 of the 64 runs finished before the runs stopped on 2026-11-27.

Both formulas say kept only falls. Point 3 above says the cosine runs at widths 768 to 2048 will rise late and
the constant-schedule runs will not.

## Limits

- Shifts in ln c that the formula does not explain: constant schedule -0.21, 1 layer -0.24, 512 steps +0.22.
- The window ends at 45% or 70% of the run in every run, so S_pre is tested at two window positions only. Other
  choices for it score worse: whole-run sum 0.0705, sum before the window starts 0.0642.
- Facts are shown in one window and never again. One optimizer (Muon), one vocabulary size.

## Reproduce

Run from the repo root. The problem folder is `problems/forgetting-curve`.

```bash
python3 core/score.py forgetting-curve drafts/forgetting-curve-shape/two_limits.py
python3 core/score.py forgetting-curve drafts/forgetting-curve-shape/ratio_clock.py
python3 drafts/forgetting-curve-shape/curve_map.py problems/forgetting-curve/data/llm.jsonl.gz drafts/forgetting-curve-shape/figures/map.svg
```

Grid-4 predictions and their score (run from this folder; the score needs the grid's result file):

```bash
python3 grid4_predict.py <problem data .jsonl.gz> <grid job file .jsonl> results/grid4_predictions.json two_limits.py ratio_clock.py <clock_zb.py> <chang_power.py>
python3 grid4_score.py results/grid4_predictions.json <results .jsonl>
python3 grid4_score.py results/grid4_predictions_wide.json <results .jsonl>
```
