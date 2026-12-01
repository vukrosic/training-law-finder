# Known variants and closest papers

Formulas that were already reported but are not on the leaderboard go here as `.py` files;
`tools/novelty_check.py` compares a candidate with them too. None yet.

| file | constants | score 1 | reported in |
|---|---|---|---|

## Closest papers

- **Carlini et al. 2022**, "Quantifying Memorization Across Neural Language Models",
  [arXiv:2202.07646](https://arxiv.org/abs/2202.07646). Memorization rises log-linearly with the number of
  duplicates of a sequence. Scored here as [carlini_loglinear](../formulas/carlini_loglinear.py): 2.7953.
- **Kandpal et al. 2023**, "Large Language Models Struggle to Learn Long-Tail Knowledge",
  [arXiv:2211.08411](https://arxiv.org/abs/2211.08411). Accuracy on a fact is log-linear in how many documents hold it.
- **Chang et al. 2024**, "How Do Large Language Models Acquire Factual Knowledge During Pretraining?",
  [arXiv:2406.11813](https://arxiv.org/abs/2406.11813). Facts seen more often are forgotten more slowly after the
  last exposure; forgetting follows a power law in steps.
- **Allen-Zhu and Li 2024**, "Physics of Language Models: Part 3.3", [arXiv:2404.05405](https://arxiv.org/abs/2404.05405).
  Knowledge stored per parameter depends on exposures per fact (100 vs 1,000).
- **Our own problems**: [forgetting](../../forgetting/) and [forgetting-curve](../../forgetting-curve/) predict the
  share kept, averaged over repeat counts; retain_clock reuses their learning-rate clock.

## Published claims checked against our runs (2026-11-27)

| claim | source | status | our evidence |
|---|---|---|---|
| Memorization rises log-linearly with duplicates | Carlini et al. 2022 | partly confirmed | the log-linear law scores 2.80 vs 3.31 for a constant; mean gain by k is -1.39, -0.18, -0.10, 0.21, 2.06, 2.66, 3.41 bits for k = 2-128, so the gain is flat or negative up to k = 16 and rises after, not a straight line in ln k |
| Accuracy is log-linear in document count | Kandpal et al. 2023 | contradicted here | same shape as above: no gain below k = 16 after later training |
| Facts seen more often forget more slowly | Chang et al. 2024 | untested | open task 1 in [DIRECTION.md](../DIRECTION.md) |
| Knowledge per parameter depends on exposures per fact | Allen-Zhu and Li 2024 | untested | needs runs at capacity; see fact-memorization |
