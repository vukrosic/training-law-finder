# Leaderboard: repeat-retention

Score 1 = mean held-out RMSE per group (lower is better). Rebuilt by `python3 core/leaderboard.py repeat-retention`.
"all" scores every model family combined; other tables score one family (`--family`).
★ = the formula to beat: the best score among formulas whose constants each earn their place (rule 2 in [problems/README.md](../README.md#rules)).

## all

| # | Formula | Constants | Score 1 | Worst group | In-sample | Rows | Author | Date |
|---|---|---|---|---|---|---|---|---|
| 1 | ★ [retain_clock.py](../../problems/repeat-retention/formulas/retain_clock.py) | 13 | 1.3670 | 3.0697 (2048) | 1.1532 | 8981 | maintainers | 2026-11-27 |
| 2 | [carlini_loglinear.py](../../problems/repeat-retention/formulas/carlini_loglinear.py) | 2 | 2.7953 | 5.3124 (2048) | 2.3546 | 8981 | maintainers | 2026-11-27 |
| 3 | [mean.py](../../problems/repeat-retention/formulas/mean.py) | 1 | 3.3136 | 6.0559 (2048) | 2.8408 | 8981 | maintainers | 2026-11-27 |
