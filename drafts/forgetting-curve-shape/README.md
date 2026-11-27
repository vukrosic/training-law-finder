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
- No paper we found states the ratio `S_now / S_pre` or the two regimes.

## Limits

- Wide models stay the worst groups (0.06 to 0.08). The error left is mostly one shift per run: a free shift per
  run would give 0.0295.
- Shifts in ln c that the formula does not explain: constant schedule -0.21, 1 layer -0.24, 512 steps +0.22.
- The window ends at 45% or 70% of the run in every run, so S_pre is tested at two window positions only. Other
  choices for it score worse: whole-run sum 0.0705, sum before the window starts 0.0642.
- Facts are shown in one window and never again. One optimizer (Muon), one vocabulary size.
- The data file holds 1,283 runs. The docstring of the problem says 1,441.

## Reproduce

The problem folder `problems/forgetting-curve` is needed (not on main when this was written).

```bash
python3 core/score.py forgetting-curve drafts/forgetting-curve-shape/two_limits.py
python3 core/score.py forgetting-curve drafts/forgetting-curve-shape/ratio_clock.py
python3 drafts/forgetting-curve-shape/curve_map.py problems/forgetting-curve/data/llm.jsonl.gz drafts/forgetting-curve-shape/figures/map.svg
```
