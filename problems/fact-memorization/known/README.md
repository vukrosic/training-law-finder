# Known variants and closest papers

Formulas that were already reported but are not on the leaderboard go here as `.py` files;
`tools/novelty_check.py` compares a candidate with them too. None yet.

| file | constants | score 1 | reported in |
|---|---|---|---|

## Closest papers

- **Kandpal et al. 2023**, "Large Language Models Struggle to Learn Long-Tail Knowledge",
  [arXiv:2211.08411](https://arxiv.org/abs/2211.08411). Question-answering accuracy rises log-linearly with the
  number of training documents about the fact. Scored here as [kandpal_loglinear](../formulas/kandpal_loglinear.py): 4.1928.
- **Carlini et al. 2022**, "Quantifying Memorization Across Neural Language Models",
  [arXiv:2202.07646](https://arxiv.org/abs/2202.07646). Memorization grows log-linearly with model size and with
  how many times a sequence is duplicated.
- **Allen-Zhu and Li 2024**, "Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws",
  [arXiv:2404.05405](https://arxiv.org/abs/2404.05405). Models store about 2 bits of knowledge per parameter once
  each fact is seen about 1,000 times; fewer exposures give less. A formula here can test that limit:
  stored bits = n_facts x (bits at k = 1 minus fact_bits), against 2 x nonemb_params.
- **Morris et al. 2025**, "How Much Do Language Models Memorize?", [arXiv:2505.24142](https://arxiv.org/abs/2505.24142).
  About 3.6 bits per parameter of capacity for GPT-style models before they start to generalize.
- **Chang et al. 2024**, [arXiv:2406.11813](https://arxiv.org/abs/2406.11813). Fact acquisition is a small gain per
  exposure that partly fades before the next one; this ties memorization to forgetting (see ../../forgetting-curve/).

## Published claims checked against our runs (2026-11-27)

| claim | source | status | our evidence |
|---|---|---|---|
| Loss or accuracy is log-linear in repeats | Kandpal et al. 2023, Carlini et al. 2022 | contradicted | the curve is S-shaped in ln k: sigmoid_k 2.60 vs log-linear 4.19; mean bits by k = 1..256: 16.23, 14.48, 12.61, 10.47, 7.44, 5.25, 3.70, 2.13, 1.42 |
| Memorization grows with model size | Carlini et al. 2022 | untested cleanly | bits at the largest k have no monotone trend across the 8 widths; widths and fact counts are tangled in these runs |
| About 2 bits per parameter at capacity | Allen-Zhu and Li 2024 | untested | median 0.004, max 0.181 stored bits per non-embedding parameter: no run is near capacity |
| About 3.6 bits per parameter | Morris et al. 2025 | untested | same reason |
| Muon and Adam differ in repeats needed | none | untested | open task 4 in [DIRECTION.md](../DIRECTION.md) |
