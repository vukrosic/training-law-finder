# Repeat retention: how much does showing a fact more times help it survive later training?

A language model sees 64 facts during one window of training (20%-45% of the steps, or 45%-70%). Each fact is
shown k times, with k = 1, 2, 4, ... 128. After the window the model trains on plain text and forgets.
**Predict, for each repeat count k, how much better the model knows those facts at the end of training than
facts it saw only once, from the training settings alone.**

Who would use the answer: anyone who shows rare data early in training (a domain, a language, facts) and must
decide how many times to repeat it so enough is left at the end.

## Data

`data/llm.jsonl.gz`: 1,283 real runs (0.06 MB), the same runs as [forgetting-curve](../forgetting-curve/)
(decoder-only, Muon, 1,024-token vocabulary, from the public run table on Hugging Face). `rows()` in problem.py
turns each run into 7 rows, one per repeat count k = 2, 4, ... 128, so there are 8,981 rows.

| setting | values |
|---|---|
| width | 24 to 2048 (17 widths with 5+ runs; 471 runs at 64, 5 at 2048) |
| layers | 1-12 |
| steps | 512-16,384 (1,053 runs at 1,024) |
| fact window | A = 20%-45% (1,167 runs), B = 45%-70% (116) |
| schedule | cos, wsd, const; min_lr_frac 0-1; weight decay 0-1; batch 16-1024; peak learning rate 0.002-0.032 |

Target: `gain_bits` = (loss in bits on the answers of facts seen once) - (loss on facts seen `k_rep` times), at the
end of training. 0 means the extra repeats left nothing; values run from -4.4 to 18.9 bits. Small k is often below 0
(mean -1.4 bits at k = 2): each repeat count has its own set of facts, and some sets are harder than others. A formula may read
`k_rep`, every run setting and `S_end` (sum of the learning rate from the window end to the end of training).
Columns: [core/columns.yaml](../../core/columns.yaml).

Floor 0.167 bits: pooled spread of `gain_bits` over runs with identical settings (336 setting-and-k groups,
728 rows; most pairs are the same settings on two machines).

Tested range: widths 24 to 2048, 1 to 12 layers, 512 to 16,384 steps, repeat counts 2 to 128. A paper on this problem states this range.

## Commands

Problem name for every tool: `repeat-retention`. Formula to beat: `formulas/retain_clock.py` (★). Published baseline: `formulas/carlini_loglinear.py`.

```bash
nice -n 10 python3 core/score.py repeat-retention problems/repeat-retention/formulas/retain_clock.py     # one score run: 33-58 s on a laptop (M-series, 2026-11-27; plan 3-6 candidates in 5 minutes)
nice -n 10 python3 core/score.py repeat-retention work/<slug>/formulas/c01.py               # your candidate
nice -n 10 python3 core/score.py repeat-retention work/<slug>/formulas/c01.py --slice window  # one slice of the map below, one fold: a few seconds
```

`tools/novelty_check.py` takes several minutes on this problem; the slice map in [DIRECTION.md](DIRECTION.md) was made with it on 2026-11-27, so use that map during the search, check a slice fix with `--slice <column>`, and run novelty_check once, on the final formula. When you add a constant to a copied formula, extend the start vector in its `fit()` too.

## Best formulas

| formula | constants | score 1 | idea |
|---|---|---|---|
| [retain_clock](formulas/retain_clock.py) | 13 | 1.3670 | log-linear gain in k, times the learning-rate forgetting curve after the window |
| [carlini_loglinear](formulas/carlini_loglinear.py) | 2 | 2.7953 | published: log-linear in the repeat count (Carlini et al. 2022, Kandpal et al. 2023) |
| [mean](formulas/mean.py) | 1 | 3.3136 | constant |

Floor 0.167. Gap from retain_clock to the floor: 1.20 bits (8 times the floor). Full table: [LEADERBOARD.md](LEADERBOARD.md).
Open tasks and the slice map: [DIRECTION.md](DIRECTION.md).

## Published work to beat

See [known/README.md](known/README.md). The log-linear repeat law (Carlini et al. 2022, Kandpal et al. 2023) is the
scored baseline; it has no term for forgetting after the data stops.
