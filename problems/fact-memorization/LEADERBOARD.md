# Leaderboard: fact-memorization

Score 1 = mean held-out RMSE per group (lower is better). Rebuilt by `python3 core/leaderboard.py fact-memorization`.
"all" scores every model family combined; other tables score one family (`--family`).
★ = the formula to beat: the best score among formulas whose constants each earn their place (rule 2 in [problems/README.md](../README.md#rules)).

## all

| # | Formula | Constants | Score 1 | Worst group | In-sample | Rows | Author | Date |
|---|---|---|---|---|---|---|---|---|
| 1 | ★ [sigmoid_k.py](../../problems/fact-memorization/formulas/sigmoid_k.py) | 9 | 2.6008 | 3.3704 (256) | 2.5351 | 2232 | maintainers | 2026-11-27 |
| 2 | [kandpal_loglinear.py](../../problems/fact-memorization/formulas/kandpal_loglinear.py) | 2 | 4.1928 | 4.7855 (160) | 4.1009 | 2232 | maintainers | 2026-11-27 |
| 3 | [mean.py](../../problems/fact-memorization/formulas/mean.py) | 1 | 6.5566 | 7.3406 (512) | 6.5115 | 2232 | maintainers | 2026-11-27 |
