# Mixture-of-experts load balance vs the router's settings

Question 6 of [TREE.md](../TREE.md). Data: 13,039 mixture-of-experts runs in `other_searches.jsonl.gz` with
`load_cv`, `maxvio` and `zero_expert`. No problem folder and no noise floor. Searched 2026-11-27. Format
and status values: [README.md](README.md).

**Short version.** The papers propose balancing methods and compare them on the loss. Almost none
gives load balance as a function of a setting. The closest are Sun 2025 (with the bias update the
imbalance starts high and falls slowly) and Hernanz 2026 (under Muon a higher learning rate makes the
first layer harder to balance). Both show in our runs. No formula for the imbalance against the number of
experts, the run length and the bias rate was found.

Our runs with 3 experts per token (`python3 literature/checks/first_looks.py moe`). load_cv = spread of
tokens over experts, 0 is even:

| Steps | Experts | Balancing | Runs | load_cv | maxvio | load_cv against ln(learning rate), correlation |
|---|---|---|---|---|---|---|
| 150 | 16 | bias update, rate 0.001 | 6,522 | 0.82 | 2.10 | +0.25 |
| 150 | 16 | quantile | 42 | 0.32 | 0.65 | +0.13 |
| 150 | 64 | bias update | 1,422 | 1.55 | 8.51 | +0.46 |
| 300 | 16 | bias update | 498 | 0.70 | 1.87 | +0.17 |
| 300 | 64 | bias update | 219 | 1.65 | 9.02 | +0.02 |
| 600 | 16 | bias update | 1,897 | 0.43 | 1.05 | +0.18 |
| 600 | 16 | quantile | 14 | 0.34 | 0.67 | +0.11 |
| 600 | 64 | bias update | 309 | 1.00 | 5.05 | +0.47 |

No run has an unused expert. Width (64 to 160) shows no relation to load_cv (correlation 0.00 to 0.05 with
16 experts). The runs come from searches over other settings, so these are means, not a controlled test.
One group of 899 runs with 261 steps has the opposite sign for the learning rate (−0.47).

## Published claims

| Paper | Claim | Formula | Status on our runs |
|---|---|---|---|
| Wang et al., [2408.15664](https://arxiv.org/abs/2408.15664), 2024-08 | A bias per expert, moved after every step by the expert's recent load, keeps the load balanced with no extra loss term, and gives a better loss and balance than an auxiliary loss. Up to 3B parameters. | bias += rate × sign(mean load − own load) (in the paper) | **untested** against an auxiliary loss: no run uses one alone. This is the method of 12,981 of our runs. In short runs it is far from balanced (load_cv 0.82 at 150 steps). |
| Sun, [2502.15451](https://arxiv.org/abs/2502.15451), 2025-02 | With the auxiliary loss and with the bias update the imbalance is high in the first steps and falls slowly; an integer-programming method balances from the first step. 16 and 64 experts. | none | **confirmed by our runs** for the bias update: load_cv 0.95 at 150 steps, 0.51 at 600, 0.38 at 2,400 (all runs), and a method that balances from the start (quantile) has 0.32 at 150 steps. The integer-programming method is untested. |
| Hernanz, [2610.37914](https://arxiv.org/abs/2610.37914), 2026-10 | Under Muon the biases of the first mixture-of-experts layer spread about twice as far as under Adam with decoupled weight decay; the busiest expert gets 4 to 7 times its fair share after warmup; halving the Muon learning rate removes most of it. 55M and 108M active parameters. | none | **confirmed by our runs** in direction for the learning rate: load_cv rises with it in the 8 groups above and falls in the 261-step group. Per-layer load is not in the table, so the first-layer part is untested. |
| Han and Zhong, [2512.03915](https://arxiv.org/abs/2512.03915), 2025-12 | Theory: the bias update is a primal-dual method for an assignment problem, with a guarantee of approximate balance and a regret that grows as the logarithm of the steps for some step sizes. | bounds in the paper | **untested.** A fair first task: compare the bound with load_cv against steps. |
| Hou and Yurtsever, [2611.09252](https://arxiv.org/abs/2611.09252), 2026-11 | The auxiliary loss acts as a proportional controller and the bias update as an integral controller on the sign of the load error; only the integral term removes a lasting imbalance. | controller family in the paper | **untested.** An integral controller with a fixed small gain explains the slow fall above; not checked. |
| Neitemeier et al., [2609.28053](https://arxiv.org/abs/2609.28053), 2026-09 | Balancing by exact quantiles of the router scores over the whole batch improves balance over approximate quantiles. 7.5B parameters. | none | **untested** (exact against approximate). Our 56 quantile runs are better balanced than the bias update at the same length: 0.32 against 0.82 at 150 steps, 0.34 against 0.43 at 600. |
| Hu et al., [2512.16248](https://arxiv.org/abs/2512.16248), 2025-12 | With 96 experts and one expert per token the usual balancing loss stops working in the lower layers. | none | **untested.** Every run here sends a token to 3 experts. |
| Omi et al., [2506.14038](https://arxiv.org/abs/2506.14038), 2025-06 | A balancing loss that keeps similar tokens on the same experts converges 36% faster than a common balancing loss. | none | **untested.** |
| Ahrac et al., [2605.12476](https://arxiv.org/abs/2605.12476), 2026-05 | Auxiliary balancing losses make the router's directions about three times more alike; a router made of running means of each expert's tokens balances well with no loss term. | none | **untested.** |
| Wang et al., [2604.09780](https://arxiv.org/abs/2604.09780), 2026-04 | Which expert a token goes to follows from the similarity of hidden states; a balancing loss removes shared directions, which can explain collapse with small batches. | none | **untested.** Batch size is 16 in the runs looked at. |

Background, no claim about load balance in the abstract: Fedus et al.
[2101.03961](https://arxiv.org/abs/2101.03961) (auxiliary loss, coefficient 0.01 in the paper), Shazeer et
al. [1701.06538](https://arxiv.org/abs/1701.06538), Krajewski et al.
[2402.07871](https://arxiv.org/abs/2402.07871) and Tian et al.
[2507.17702](https://arxiv.org/abs/2507.17702) (scaling laws for the loss of mixture-of-experts models),
Kim et al. [2608.20061](https://arxiv.org/abs/2608.20061) (learning-rate transfer). The 10 abstracts of the
table and Tian et al. were read on arxiv.org on 2026-11-27; the other four by the search agent only.

## Compare against

1. **Wang et al. 2024, the bias update at rate 0.001:** load_cv 0.82 at 150 steps and 0.43 at 600 with
   16 experts; 1.55 and 1.00 with 64.
2. **Quantile balancing (Neitemeier et al. 2026 for the exact form):** 0.32 at 150 steps, 0.34 at 600.
3. **Hernanz 2026:** for any claim about Muon, the learning rate and load balance.

## What nobody has answered

- **A formula for the imbalance against the number of experts, the steps and the bias rate.** A bias
  that moves 0.001 per step can travel 0.15 in 150 steps; whether that alone explains the table is not
  checked and not published as far as this search found.
- **Load balance against the learning rate, as a curve.** Hernanz reports one halving at one size.
- **Experts per token.** No paper found varies it at a fixed number of experts and reports the load.
  Our runs cannot answer it: 13,035 of 13,039 use 3.
- **What the imbalance costs.** No paper found gives the loss as a function of load_cv at fixed
  settings. The columns `load_cv` and `val_loss` are both in the table.

Before a formula search this question needs runs that vary the bias rate, the experts per token and the
balancing method on purpose, with repeats for a noise floor.

## Searches run (2026-11-27)

One search agent, all years and December 2025 to November 2026, 15 papers returned (8 from the last 12
months); 11 abstracts read again on arxiv.org. Queries covered: loss-free balancing, load_cv and experts
per token, maxvio, router collapse, Switch Transformer, sigmoid against softmax routers, scaling laws for
expert size, learning rate and the bias update, OLMoE. Not searched yet: ST-MoE, expert choice routing,
DeepSeekMoE and DeepSeek-V3 reports, router noise, router entropy. Seen and not opened: 2403.07816,
2604.07030, 2601.03577, 2605.29121, 2610.40577, 2608.10605, 2505.10860, 2503.16057, 2208.02813, 2401.06066,
2508.07785, 2512.23070, 2605.08292, 2505.22323, 2605.15403, 2601.08215, 2503.05066, 2402.01739, 2310.10837,
2508.12801, 2401.15969, 2509.25826, 2501.15103.
