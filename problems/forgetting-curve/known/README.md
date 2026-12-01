# Known variants and closest papers

Formulas that were already reported but are not on the leaderboard go here as `.py` files;
`tools/novelty_check.py` compares a candidate with them too. None yet.

| file | constants | score 1 | reported in |
|---|---|---|---|

## Closest papers

- **Chang et al. 2024**, "How Do Large Language Models Acquire Factual Knowledge During Pretraining?",
  [arXiv:2406.11813](https://arxiv.org/abs/2406.11813). Retention of an injected fact decays as a power law in
  steps after it was seen; larger batches and deduplicated data forget more slowly. Scored here as
  [chang_power](../formulas/chang_power.py): 0.1588.
- **Bordt et al. 2025**, "How Much Can We Forget about Data Contamination?", [arXiv:2410.03249](https://arxiv.org/abs/2410.03249).
  Cumulative weight decay bounds how much of an old update survives. It predicts no forgetting at weight decay 0,
  which is 1,079 of the 1,283 runs here.
- **Bergsma et al. 2026**, "Predicting Training Re-evaluation Curves Enables Effective Data Curriculums for LLMs",
  [arXiv:2509.25380](https://arxiv.org/abs/2509.25380). The loss on each past batch follows the moving-average
  weights that the learning rate and weight decay give each step (Adam with weight decay).
- **Tirumala et al. 2022**, "Memorization Without Overfitting", [arXiv:2205.10770](https://arxiv.org/abs/2205.10770).
  Larger models memorize faster and forget less; a forgetting baseline rises with model size.
- **Ibrahim et al. 2024**, "Simple and Scalable Strategies to Continually Pre-train LLMs", [arXiv:2403.08763](https://arxiv.org/abs/2403.08763).
  Re-warming and re-decaying the learning rate controls forgetting of earlier data.
- **Our own forgetting problem**, [../forgetting/](../../forgetting/): end_z2 predicts only the end of training on 375 of these runs.

## Published claims checked against our runs (2026-11-27)

Evidence is the fitted ★ clock_zb on all 1,283 runs (z coefficients; higher z means less kept) unless stated.

| claim | source | status | our evidence |
|---|---|---|---|
| Kept falls as a power law in steps since the facts | Chang et al. 2024 | contradicted as the clock | Kept does fall with time, but steps is the worse clock: at 2 constants each, the learning-rate sum after the window scores 0.1297 vs 0.1588 for the power law in steps |
| Larger batches forget more slowly | Chang et al. 2024 | confirmed | ln batch coefficient -0.264 (more kept at larger batch) |
| No forgetting at weight decay 0 | Bordt et al. 2025 | contradicted | the 1,079 runs at wd 0 keep 13.1% on average at the end of training |
| More weight decay, more forgetting | Bordt et al. 2025 | confirmed, not monotone in the raw means | wd coefficient +1.215; mean kept at the end: wd 0 0.131, 0.1 0.115, 0.3 0.202, 1.0 0.080 (other settings differ between wd values) |
| Larger models forget less | Tirumala et al. 2022 | confirmed, flattening | -0.355 ln w + 0.113 ln² w: kept rises with width up to about width 1,200, then flat |
| Depth changes forgetting | none claims it | no relation | ln layers coefficient +0.004 at fixed width |
| Loss on past batches follows the weight-decay moving average | Bergsma et al. 2026 | untested | their setting is Adam with weight decay; these runs use Muon |
| Re-warming the learning rate controls forgetting | Ibrahim et al. 2024 | untested | re-warm runs are left out of this problem |
