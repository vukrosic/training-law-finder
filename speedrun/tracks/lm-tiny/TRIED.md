# lm-tiny: what was tried

Read this before you run an idea, so nobody repeats it. One row per idea, not per run: when you rerun an idea, update its
row. Columns: the best setting found, its change in bpb against the reference named in the section (negative is
better), and the verdict. Records have their own README; raw per-run logs are not in git.

Keep it lean: one line per idea, at most one sentence of why, no run logs, no plots. Remove a row only when a later
row replaces it. Add your rows in the same pull request as your record, or alone.

Every run with its exact settings: [experiments/optimizer/runs.tsv](experiments/optimizer/runs.tsv), reproduce
any row with [experiments/optimizer/optim.py](experiments/optimizer/optim.py).

Verdicts: **kept** (in a record), **better** (helps, not yet in a record), **tie** (within 0.002), **worse**.

## Optimizer (reference: muon-momentum-0.6, 1e14 FLOPs, first 200 validation docs = 1.8930)

Run-to-run noise at this size: 0.0005 (1.8933, 1.8928).

| idea | best setting | Δ bpb | verdict | date |
|---|---|---|---|---|
| Muon lr up from 0.05 | 0.1 (0.15 worse at 1e14) | -0.04 | kept | 2026-12-04 |
| Muon momentum down from 0.95 | 0.6 (0.8: +0.012, 0.4: +0.004); 0.5 with Sinkhorn normalization | -0.012 vs 0.8 | kept | 2026-12-05 |
| momentum schedule | 0.6 to 0.95 over the cooldown: +0.011; 0.8 to 0.3: +0.009 | +0.009 | worse | 2026-12-05 |
| cooldown length | 0.7 of steps: +0.0004; 1.0: +0.003 (0.4 is the reference) | 0 | tie | 2026-12-04 |
| cooldown shape | 1 - sqrt instead of linear | +0.003 | worse | 2026-12-04 |
| batch 32 instead of 64 (2x steps) | lr 0.1, momentum 0.6, full validation set | +0.009 | worse | 2026-12-04 |
| momentum after orthogonalizing (average the orthogonal updates, not the gradients) | momentum 0.6 | +0.012 | worse | 2026-12-04 |
| scale each update by gradient norm / its running mean, per matrix | power 0.5 | +0.006 | worse | 2026-12-04 |
| Sinkhorn normalization of the update (rows then columns to equal RMS, keep the norm, no state) | 3 rounds, momentum 0.5; 1 round -0.0045, 10 rounds -0.0043 | -0.0066 | kept | 2026-12-05 |
| columns only to equal RMS | momentum 0.6 | -0.004 | better | 2026-12-05 |
| NorMuon (per-row second moment of the update) | beta2 0 to 0.95 all -0.003 to -0.005: the memory does not matter, equal rows do | -0.0048 | better | 2026-12-05 |
| AdaMuon (elementwise second moment of the update) | lr 0.03, 3e13 FLOPs | +0.04 | worse | 2026-12-04 |
| MARS correction (gradient + γ (gradient - previous)) | γ 0.1 at momentum 0.6, 3e13 | +0.006 | worse | 2026-12-04 |
| Polar Express Newton-Schulz coefficients | 3e13 FLOPs | -0.001 | tie | 2026-12-04 |
| exact polar factor (eigendecomposition) instead of Newton-Schulz | 1e14, 259 s train | +0.0026 | worse | 2026-12-05 |
| Shampoo (running row and column covariances, inverse 4th roots) | statistics of the momentum, beta2 0 (= exact polar); beta2 0.5 +0.007, 0.9 +0.04 at 3e13; gradient statistics +0.9 | 0 | tie | 2026-12-05 |
| quasi-hyperbolic momentum (separate Nesterov weight nu) | momentum 0.95 nu 0.5, 3e13 | +0.0015 | worse | 2026-12-05 |
| blend the orthogonal update with the raw momentum | 0.2 raw: +0.018; -0.2 diverges | +0.018 | worse | 2026-12-05 |
| per-group Muon lr | MLP x0.7 +0.001, MLP x1.5 +0.009, attention x1.5 +0.003 | +0.001 | tie | 2026-12-05 |
| batch 128 instead of 64 (half the steps) | momentum 0.6, lr 0.1; with momentum 0.4 and lr 0.15 +0.026 | +0.021 | worse | 2026-12-05 |
| no Nesterov | 3e13 FLOPs | +0.03 | worse | 2026-12-04 |
| cautious masking (drop update entries against the gradient) | 3e13 FLOPs | +0.06 | worse | 2026-12-04 |
| Muon on the output head | lr 0.03, 1e14 FLOPs | +0.015 | worse | 2026-12-05 |
| Adam on block matrices instead of Muon | 3e13 FLOPs | +0.11 | worse | 2026-12-04 |
| weight decay on block matrices | 0.1 | +0.008 | worse | 2026-12-04 |
| head lr 0.016 instead of 0.008 | 3e13 FLOPs | +0.02 | worse | 2026-12-04 |
| embedding lr other than 0.6 | 0.3: +0.005, 0.9: +0.007 at 1e14 (0.3 looked better at 3e13) | +0.005 | worse | 2026-12-05 |
| head lr 0.004, Adam beta2 0.99 or 0.8 | 3e13 FLOPs | +0.002 | worse | 2026-12-05 |
| Adam beta1 0.7 instead of 0.8 | 3e13 FLOPs | -0.002 | tie | 2026-12-04 |

Lesson: at 3e13 FLOPs (123 steps) a higher lr and a smaller batch looked better; at 1e14 they were worse. Screen
step-count-sensitive changes at the full budget.

Lesson: at 412 steps, every kind of averaging over past steps hurt or did nothing (momentum schedules, momentum
after orthogonalizing, Shampoo and NorMuon statistic memory). What helped is shaping the current step's update.

## Optimizer, round 2 (reference: muon-sinkhorn-norm, 1e14 FLOPs, first 200 validation docs = 1.8864)

| idea | best setting (and the other settings tried) | Δ bpb | verdict | date |
|---|---|---|---|---|
| lr of the RMSNorm gains (Adam), down from 0.04 | 0.02 (0.08: +0.017), 0.01 and 0 not run in this screen. See the [full CPU comparison at 0.0025](records/2026-12-13_rmsnorm-lr-0025/) below. | -0.0094 | better | 2026-12-05 |
| cap every block-matrix row norm after each step | radius 2.4 (2.0: +0.0005; 2.4 with lr 0.13: -0.0005); trained rows have norm 1.6-2.3 | -0.0011 | tie | 2026-12-05 |
| keep every block-matrix row on a sphere | radius 2 (radius 0.58: +0.09) | +0.016 | worse | 2026-12-05 |
| Sinkhorn instead of Newton-Schulz (no orthogonalization) | momentum 0.3 (lr 0.05, 0.1, 0.2; momentum 0.5, 0.9; sign(m) first: +0.12) | +0.094 | worse | 2026-12-05 |
| Sinkhorn before Newton-Schulz as well | 1 round (3 rounds: +0.005) | +0.004 | worse | 2026-12-05 |
| Newton-Schulz steps with Sinkhorn | 7 (3: +0.006, 2: +0.061) | +0.0013 | worse | 2026-12-05 |
| alternate Newton-Schulz and Sinkhorn once more | 1 extra round (costs 15 steps of the budget) | +0.005 | worse | 2026-12-05 |
| Sinkhorn at half strength (divide by RMS^0.5) | 3 rounds | +0.0003 | tie | 2026-12-05 |
| update size rule sqrt(rows/cols) or 1 instead of sqrt(max(1, rows/cols)) | ratio at lr 0.1; 1 at lr 0.12: +0.004 | +0.0036 | worse | 2026-12-05 |
| average of the weights over the cooldown (EMA) | decay 0.9 (0.95: +0.0004) | +0.0002 | tie | 2026-12-05 |
| lr warmup | 5% of steps | +0.0036 | worse | 2026-12-05 |

Lesson: equal singular values (Newton-Schulz) are needed; equal rows and columns on their own are far worse.

Open leads:
- RMSNorm gain LR follow-up (2026-12-13, CPU FP32, seed 0, all 1,000 docs, 1e14 FLOPs).
  LR 0.0025 gave 1.8607 vs 1.8753 for the matched 0.04 control (-0.0146 bpb). M4 rerun pending.
- Training time: timed in turns against the baseline on the M4 (fresh process per round, fastest of 4 rounds of 20
  steps), muon-momentum-0.6 trains in 0.99-1.00x the baseline's time and muon-sinkhorn-norm in 1.06-1.12x (the
  Sinkhorn rounds add many small kernels per matrix). Identical scripts measure 0.97-1.04x.
- The cap is a flat 163 s of training in the maintainer's rerun on an idle MacBook M4, not a ratio to the
  baseline (decided 2026-12-05). The logged times come from different days: the baseline's 162.4 s is from
  2026-11-27, and muon-momentum-0.6 logged 141.5 s although it trains at the baseline's speed, so the Mac was
  about 13% faster when the two Muon records ran. muon-sinkhorn-norm logged 150.4 s (12.6 s under); at
  1.06-1.12x the baseline's 162.4 s it would take 172-182 s, over the cap, on a Mac as slow as on 11-27.
- muon-sinkhorn-norm stays the record, rerun pending: one rerun on an idle Mac. Over 163 s, it comes off the
  board and muon-momentum-0.6 (1.8834) is the record.
- To keep a Sinkhorn record under the cap with a margin, make the normalization cheaper: the Sinkhorn row above
  has 1 round at -0.0045 and 3 rounds at -0.0066.

## Earlier records with lookup tables, before the 163 s cap (reference: the search size in [search/NOTES.md](search/NOTES.md))

| idea | best setting | Δ bpb | verdict | date |
|---|---|---|---|---|
| hashed bigram table | 16384 x 64, table lr 0.3 | -0.22 | kept | 2026-11-28 |
| value embeddings | 3 layers | -0.014 | kept | 2026-11-28 |
| 3 layers instead of 4 | with the bigram table | -0.04 | kept | 2026-11-28 |
| 4,096-token tokenizer | alone -0.20; tables then exceed 16 MB at 4 layers | -0.20 | kept (sp4096-one-layer) | 2026-11-28 |
| half batch | | -0.002 | tie | 2026-11-28 |
| quarter batch | | +0.026 | worse | 2026-11-28 |
