# How final loss depends on schedule shape and the learning-rate sum (2026-11-27)

Question: does the final loss depend on the schedule only through the learning-rate sum (the area under
lr(step)), or does the shape matter too?

Data:
- 14,242 branched runs (family `sl` in the run table). They are grouped into worlds, 1,102 of which have a
  constant-lr run. All runs of a world share steps 0-19 through one checkpoint. Each run then trains to
  step T with its own schedule (const, cosine, WSD) and peak (m = 0.125-4 times the width's base lr,
  base = 0.008·(64/width)^0.5). Widths are 32-384; most runs have 320 steps.
- The 1,163 plain runs of `problems/final-loss`.

Target: gain = loss of a run − loss of the constant-lr run with the same world and peak. There are 9,408
such pairs. Their sd is 0.153 and their mean is −0.178.

Score 1 is the mean RMSE of the predicted gain on held-out widths (leave-one-width-out). Each formula
is fitted with a free offset per world.

Floor: 0.051. This is √2 times 0.036, the sd of the loss between reruns with identical settings and an
identical replay plan. The floor quoted in the survey, 0.092, compares runs with different replay plans,
so it contains the replay effect described below.

## Finding 1: most of the measured "schedule gain" is late replay hurting the constant-lr run

Every `sl` run replays fact sentences (about 4,000 per run, about 6% of tokens). The rounds place them
at different times. The cosine run ends at nearly the same loss in every round, but the constant-lr run
does not. Data: width 64, cosine to 0 at m=1 against constant at m=1.

| replayed sentences in the last 10% of steps (constant run) | rounds | constant run loss | cosine run loss | gain |
|---|---|---|---|---|
| 0% (tails t10, t25, t50) | r7 | 4.18-4.22 | 4.18-4.20 | −0.04 to +0.03 |
| 13-14% | r1, r7c, r7d | 4.20-4.22 | 4.18-4.19 | −0.02 to −0.03 |
| 35-40% | r2, r3, r7 t0 | 4.27-4.35 | 4.17-4.18 | −0.11 to −0.17 |
| 56% | r4, r10, r11, sm1a | 4.52-4.58 | 4.18-4.26 | −0.30 to −0.35 |

Over all 628 such pairs, gain = −0.061 − 0.368 × (late replay share), with correlation −0.54.

A replayed sentence hurts web-text loss in proportion to the learning rate at which it is seen, and the
damage fades as later steps go by. As a formula term this is ρ·m^0.29·R, where R is the EMA
(λ = 0.97 per step) of replayed sentences per sequence times lr(step)/peak, read at the last step.

| formula (all 1,102 worlds) | constants | score 1 |
|---|---|---|
| bowl in ln(peak) | 3 | 0.2451 |
| bowl in ln(lr sum) | 3 | 0.2396 |
| Tissue et al. 2024: A·(S0 + S1)^−α − C·S2 (best λ 0.9) | 4 | 0.1492 |
| Luo et al. 2025 multi-power law | 6 | 0.1359 |
| bowl in ln(lr sum) + κ·m^g·EMA(end lr) | 5 | 0.1041 |
| bowl in ln(lr sum) + replay term, replay not weighted by lr | 4 | 0.1544 |
| bowl in ln(lr sum) + replay term weighted by relative lr | 4 | 0.0862 |
| **bowl in ln(lr sum) + replay term ρ·m^0.29·R** | **5** | **0.0798** |
| the same with the bowl in ln(peak) and a cubic term | 6 | 0.1064 |
| Tissue + replay term (fitted C ≈ 0) | 6 | 0.0759 |
| power law in the lr sum (Tissue without S2) + replay term | 5 | 0.0759 |
| multi-power law + replay term (in-sample only; its decay term fits ≈ 0) | 8 | 0.0713 in-sample |

Once the replay term is included, the annealing terms of Tissue and of the multi-power law fit to about 0.
In this data they were fitting the replay effect.

## Finding 2: in clean worlds, loss = bowl in the lr sum + an end-lr noise term

These are the 75 worlds (664 pairs, widths 32-384) with no replayed sentence in the last 10% of steps.

| formula (clean worlds) | constants | score 1 |
|---|---|---|
| bowl in ln(peak) | 3 | 0.1070 |
| bowl in ln(lr sum) | 3 | 0.0895 |
| bowl in ln(peak) + κ·m·EMA(end lr) | 4 | 0.0869 |
| power law in the lr sum | 3 | 0.0948 |
| Tissue et al. 2024 (λ 0.95) | 4 | 0.0675 |
| Luo et al. 2025 multi-power law | 6 | 0.0593 |
| **bowl in ln(lr sum) + κ·m·EMA(end lr)** | **4** | **0.0546** |

Formula: L = μ_world + 0.079·(ln(m·share) − 0.287 − 0.241·ln(width/64))² + 0.087·m·E.
- share = mean of lr(step)/peak over the branch.
- E = EMA of lr(step)/peak with λ = 0.9 per step (time constant about 10 steps), read at the last step.

What it says:
- The best peak is set by the lr sum, not by the peak. Moving the bowl to the lr sum improves the score
  by 0.032 (0.0869 → 0.0546).
- At equal lr sum, a run that ends at a low lr is lower by κ·m·(1 − E). Measured: cosine at m=2 against
  constant at m=1, both with area 1.0, gives −0.066.
- With that term, no other shape detail is needed to get within 0.004 of the 0.051 floor.

The same holds in `problems/final-loss`, which has no late replay. In lr_area (score 1 0.0839):
- dropping the end term m·min_lr_frac gives 0.0907;
- an EMA end-lr term instead gives 0.0836 (κ = 0.10 per unit of relative end lr);
- one offset for "decayed or not" gives 0.0833, with decayed runs 0.088 lower at the same lr sum.

So the annealing bonus is 0.07-0.09 in both datasets, and in both the lr sum sets the bowl center.

## Where it breaks

- **Peak 4× base:** the predicted gain is 0.15-0.20 too small. A flat lr at 4× is much worse than a
  quadratic bowl allows; decayed runs recover. A cubic term helps only 0.003.
- **Long WSD decays (decay share 0.3-0.8, round sA, width 128):** these gain about 0.10 more than
  predicted.
- **WSD at m 0.5-1 in clean worlds:** it beats area + end-lr by 0.03-0.07. This fits Hägele et al. 2024
  (WSD with a 20% cooldown matches or beats cosine) and suggests a WSD-specific term the data cannot yet
  separate.
- **Hidden settings:**
  - the `add` replay variant is off by −0.185;
  - c2 is off by −0.109;
  - moe is off by +0.10, on 20 pairs only.
- **Width 32** has the worst held-out error (0.102 on all worlds).
- **Steps:** all clean worlds have 320 steps, except 12 at 640-1,280.

## Against published laws

- Tissue et al. 2024 (arXiv:2408.11029) treats the area S1 as the clock and the annealing area S2 as a
  bonus. It has no penalty for too high a learning rate, so it cannot fit the upper side of the bowl.
  - all worlds: 0.149 against 0.080 here;
  - clean worlds: 0.068 against 0.055.
- Luo et al. 2025 (arXiv:2503.12811), the multi-power law, has a richer decay term. It loses for the
  same reason: 0.136 on all worlds, 0.059 on clean worlds. Several of its constants sit at their bounds
  (α = 4, β = 5, γ = 2).
- WSD papers (Hägele et al. 2024, arXiv:2405.18392; Wen et al. 2024, river-valley view,
  arXiv:2410.05192): both read the cooldown gain as removing lr noise at the end. The end-lr EMA term
  is that idea in one constant. The extra WSD gain listed under "Where it breaks" is not captured.
- None of these laws models when the data was seen.

## Gate 0: is it published? (2026-11-27)

One Haiku search ran 21 queries. I checked the closest papers against their arXiv abstracts. Full
texts were not read.

| claim | verdict | closest paper |
|---|---|---|
| A. The effect of a batch on the final model is weighted by the lr at the step it was seen and fades by the optimizer's implicit EMA | **published** | Bergsma, Dey, Hestness 2025, "Predicting Training Re-evaluation Curves", arXiv:2509.25380. It predicts from the optimizer's EMA coefficients how well the final model fits each batch, by when the batch was seen, and uses that to place high-quality data. |
| B. Late-replayed data confounds schedule comparisons. At equal peak, most of "cosine beats constant" came from late replay hurting the constant-lr run (gain = −0.061 − 0.368 × late replay share). With a replay term, the annealing terms of Tissue and the multi-power law fit to about 0. | **not found** | Closest: Luo et al. 2025, "How Learning Rate Decay Wastes Your Best Data", arXiv:2511.18903. It shows that a quality-ordered curriculum helps under constant lr but not under lr decay: data order and schedule interact. It does not show that schedule-law fits absorb data-timing effects. |
| C. Final loss = bowl in ln(lr sum) + κ·peak·EMA(end lr). The best peak is set by the lr sum. | **partly** | Tissue et al. 2024 (arXiv:2408.11029) and Luo et al. 2025 (arXiv:2503.12811) predict loss from the lr sum, but with no penalty for too high an lr. Bu et al. 2026, "Convex Dominance in Deep Learning I" (arXiv:2602.07145), predicts loss and the best lr from the schedule; its abstract does not show a bowl in the lr sum. |

So the new part is B: a warning plus a correction term for schedule studies whose runs differ in when
repeated or special data appear. The mechanism under it (A) is the published re-evaluation-curve
idea.

## Held-out test: rounds the fit never saw

Each round has its own replay plans. For each round, I fitted on all other rounds and scored the gain
on that round. These are 16 rounds with at least 20 pairs each.

| formula | constants | mean over held-out rounds | pair-weighted | in-sample |
|---|---|---|---|---|
| bowl in ln(lr sum) | 3 | 0.2164 | 0.2362 | 0.2333 |
| Tissue (λ 0.9) | 4 | 0.1361 | 0.1484 | |
| Luo et al. multi-power law | 6 | 0.1274 | 0.1378 | |
| bowl + κ·m·EMA(end lr), no replay term | 4 | 0.1444 | 0.1513 | |
| bowl + replay term, replay not weighted by lr | 4 | 0.1480 | 0.1575 | 0.1566 |
| **bowl + replay term ρ·m^0.29·R** | **5** | **0.0722** | **0.0756** | 0.0726 |
| power law in the lr sum + replay term | 5 | 0.0700 | 0.0734 | 0.0719 |

The replay term holds on unseen rounds: 0.0756 held out against 0.0726 in-sample.
- Per round it ranges from 0.042 (r7d) to 0.124 (r5, 40 pairs).
- r4, r10 and sm1a, the rounds with the most late replay, score 0.072, 0.061 and 0.048.
- Weighting replay by the lr at the step it was seen is what matters: without the weighting, the
  held-out score is 0.158.

## Commands

```bash
cd experiments/schedule-shape
python3 prep.py ../../data/llm/runs.jsonl.gz <rp_sl dir> /tmp/schedule_shape.pkl   # 10 s
LR_=0.97 F=rp_only python3 fit.py              # all worlds, 5 constants: 0.0798
CLEAN=1 LAM=0.9 F=bowl_ema1 python3 fit.py     # clean worlds, 4 constants: 0.0546
LAM=0.95 F=tissue python3 fit.py; F=mpl python3 fit.py; CLEAN=1 F=mpl python3 fit.py
python3 map.py                                  # clean-world map and the by-round table
cd ../.. && END=sched python3 core/score.py final-loss experiments/schedule-shape/lr_area_end.py   # 0.0833
```

Setting `HOLD=round NOLOWO=1` scores leave-one-round-out (5 s per formula). Setting `PG=1` prints per-width or per-round scores and `DIAG=1` prints residuals by schedule, round and variant.

The replay plans (`rp_sl`, 45,804 JSON files) are in the private search folder and are not
published yet, so `prep.py` cannot be run from this repo alone. Every score above was rerun from them on
2026-12-01 and matched. The run table is on Hugging Face (`vukrosic/training-laws-research`).

How the λ values were chosen: λ (end-lr EMA) and λ_r (replay EMA) were each picked from 3-4 values
(0.9, 0.95, 0.97/0.98) on in-sample and held-out scores, so each counts as half a constant.
