# Fact memorization: how well does a model know a fact it saw k times?

A language model trains on text with N made-up facts mixed in (180 to 18,410 facts). Each fact is shown k times
during training, with k spread over 1, 2, 4, ... up to 64 or 256. **Predict the loss on the facts' answers at
the end of training, for each repeat count k, from the training settings alone.**

Who would use the answer: anyone deciding how often to repeat rare data (names, facts, a new language) so a
model of a given size learns it, and how many such facts a model can hold.

## Data

`data/llm.jsonl.gz`: 260 real runs (0.01 MB), decoder-only transformers, 8,192-token vocabulary, cosine schedule,
no weight decay, from the public run table on Hugging Face. `rows()` in problem.py turns each run into one row per
repeat count, so there are 2,232 rows.

| setting | values |
|---|---|
| width | 64 (74 runs), 96, 128, 160, 192, 256, 384, 512 |
| layers | 2-12 |
| steps | 500-16,000 (87 runs at 2,000) |
| optimizer | Muon 158 runs, Adam 102 (column `opt`) |
| facts | `n_facts` 180 to 18,410; `k_max` 64 or 256 |
| batch | 16 (235 runs) or 64; sequence length 256 |

Target: `fact_bits`, the mean loss in bits on the answers of the facts shown `k_rep` times (about 13-20 bits for a
fact seen once, near 1 bit at 256 times). A formula may read `k_rep` and every run setting.
Columns: [core/columns.yaml](../../core/columns.yaml).

Floor 1.10 bits: pooled spread of `fact_bits` over runs with the same visible settings (135 groups, 333 rows).
Most of these runs drew a different set of facts (which facts were drawn is not a column), so the floor counts which facts
were drawn as noise. By k it runs from 0.64 (k = 256) to 1.58 (k = 8).

Tested range: widths 64 to 512, 2 to 12 layers, 500 to 16,000 steps, 180 to 18,410 facts, Muon and Adam. A paper on this problem states this range.

## Commands

Problem name for every tool: `fact-memorization`. Formula to beat: `formulas/sigmoid_k.py` (★). Published baseline: `formulas/kandpal_loglinear.py`.

```bash
nice -n 10 python3 core/score.py fact-memorization problems/fact-memorization/formulas/sigmoid_k.py     # one score run: about 3 s on a laptop (M-series, 2026-11-27)
nice -n 10 python3 core/score.py fact-memorization work/<slug>/formulas/c01.py               # your candidate
nice -n 10 python3 core/score.py fact-memorization work/<slug>/formulas/c01.py --slice opt     # one slice of the map below, one fold: a few seconds
```

`tools/novelty_check.py` takes several minutes on this problem; the slice map in [DIRECTION.md](DIRECTION.md) was made with it on 2026-11-27, so use that map during the search, check a slice fix with `--slice <column>`, and run novelty_check once, on the final formula. When you add a constant to a copied formula, extend the start vector in its `fit()` too.

## Best formulas

| formula | constants | score 1 | idea |
|---|---|---|---|
| [sigmoid_k](formulas/sigmoid_k.py) | 9 | 2.6008 | S-curve in ln k; model size, steps, facts and optimizer move its middle |
| [kandpal_loglinear](formulas/kandpal_loglinear.py) | 2 | 4.1928 | published: loss log-linear in the repeat count (Kandpal et al. 2023) |
| [mean](formulas/mean.py) | 1 | 6.5566 | constant |

Floor 1.10. Gap from sigmoid_k to the floor: 1.50 bits. Full table: [LEADERBOARD.md](LEADERBOARD.md).
Open tasks and the slice map: [DIRECTION.md](DIRECTION.md).

## Published work to beat

See [known/README.md](known/README.md): Kandpal et al. 2023 (log-linear in document count) is the scored baseline;
Allen-Zhu and Li 2024 (2 bits of knowledge per parameter) is the capacity limit a formula should respect.
