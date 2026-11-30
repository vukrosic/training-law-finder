# Final loss vs schedule shape and learning-rate sum

Question 4 of [TREE.md](../TREE.md). Problem folder: [problems/final-loss](../problems/final-loss/) (1,163
frozen runs, floor 0.0019, best formula 0.0839, Chinchilla 0.1471, constant guess 0.2994). Searched
2026-11-27. Format and status values: [README.md](README.md).

**Short version.** This is the most crowded question of the tree. Two published laws predict the loss
from the schedule through the sum of the learning rate plus a term for the decay (Tissue 2024, Luo 2025),
and many papers rank schedule shapes. All of them are fitted for one model size and one optimizer family.
No paper found gives one formula over width, peak, minimum learning rate and shape, and none uses Muon.
On our runs the annealing law with a model-size term scores 0.1811, worse than Chinchilla without any
learning-rate term (0.1471), because it has no optimum in the peak learning rate.

Schedules in runs where every other setting, the peak included, is the same
(`python3 literature/checks/first_looks.py schedules`):

| Schedule A | Schedule B | Pairs | A has the lower loss in | Mean loss A − B |
|---|---|---|---|---|
| constant | cosine to 0 | 113 | 25 | +0.035 |
| constant | flat, then linear to 0 over the last 20% | 110 | 0 | +0.072 |
| cosine to 0 | flat, then linear to 0 over the last 20% | 109 | 4 | +0.037 |
| cosine to 0 | flat, then linear to 0 over the last 50% | 26 | 10 | −0.003 |
| cosine to 0 | cosine to 10% of the peak | 153 | 62 | +0.009 |

## Published claims

| Paper | Claim | Formula | Status on our runs |
|---|---|---|---|
| Hoffmann et al., [2203.15556](https://arxiv.org/abs/2203.15556), 2022-03 | Loss is a sum of a model-size term and a data term. | L = E + A / N^a + B / D^b | **confirmed by our runs** as the baseline: 0.1471, half of the constant guess. `python3 core/score.py final-loss problems/final-loss/formulas/chinchilla.py` |
| Tissue et al., [2408.11029](https://arxiv.org/abs/2408.11029), 2024-08 | The loss at any step under any schedule follows from the area under the learning rate, S1, and an annealing area, S2. | L = L0 + A × S1^(−α) − C × S2 | **contradicted** across sizes and peaks: with a model-size term added it scores 0.1811 (0.1761 with tokens in S1). It says a higher learning rate always lowers the loss; our runs have a best peak. Inside one model at one peak it is untested. `python3 core/score.py final-loss literature/checks/annealing_law.py` |
| Luo et al., [2503.12811](https://arxiv.org/abs/2503.12811), 2025-03 (ICLR 2025) | A power law in the sum of the learning rate plus further power laws for the loss drop at each decay predicts unseen schedules; the schedule that minimizes it looks like flat-then-decay and beats cosine. | multi-power law (form in the paper) | **untested** as a formula. Its ranking is **confirmed by our runs**: flat with a 20% linear decay beats cosine in 105 of 109 pairs. |
| Our `lr_area`, [formulas/lr_area.py](../problems/final-loss/formulas/lr_area.py), 2026 | The learning rate enters through the mean learning rate of the schedule, with a best value that falls with width. | Chinchilla + bowl in the mean learning rate, 12 constants | **confirmed by our runs**: 0.0839, 44 times the floor. |
| Hägele et al., [2405.18392](https://arxiv.org/abs/2405.18392), 2024-05 | A constant learning rate with a short cooldown at the end matches cosine, for any training length. | none | **confirmed by our runs**, and more: at the same peak the 20% cooldown beats cosine by 0.037 on average. |
| Bergsma et al., [2502.15938](https://arxiv.org/abs/2502.15938), 2025-02 | Linear decay to zero is the best schedule; the gain over decay to 10% grows with the data per parameter. 610M parameters. | none | **contradicted** at this scale for cosine: ending at 10% of the peak is lower in 91 of 153 pairs, by 0.009. Linear decay to zero over the whole run is not in the data. |
| Defazio et al., [2310.07831](https://arxiv.org/abs/2310.07831), 2023-10 | In the worst case the best schedule is linear decay, lr ∝ 1 − t/T, and it beats cosine over 10 workloads. | lr(t) ∝ 1 − t/T | **untested.** No run decays linearly from the start. |
| Hu et al., [2404.06395](https://arxiv.org/abs/2404.06395), 2024-04 | Introduces warmup, flat, then decay as a schedule that can be extended. | none | **confirmed by our runs**: it beats a constant schedule in 110 of 110 pairs. |
| Wen et al., [2410.05192](https://arxiv.org/abs/2410.05192), 2024-10 | The flat phase makes progress that the loss hides; the decay phase reveals it. | none | **untested** as a mechanism. The size of the drop is the 0.072 of the table. |
| Dremov et al., [2508.01483](https://arxiv.org/abs/2508.01483), 2025-08 | The shape of the cooldown matters; shapes between exploring and settling win. | none | **untested.** Every cooldown here is linear. |
| Wang et al., [2512.13705](https://arxiv.org/abs/2512.13705), 2025-12 | The best share of training spent on decay follows the same pattern across model sizes, so a small model can pick it. | none in the abstract | **untested.** Two decay shares are in the data (20% and 50%); 20% is lower in the pairs above only through cosine. |
| Naganuma et al., [2603.10301](https://arxiv.org/abs/2603.10301), 2026-03 | A search over schedule shapes finds that warmup and decay are in every good schedule, that common schedules are not the best, and that weight decay changes the best shape. | none | **confirmed by our runs** for decay (88 of 113 pairs against constant). The weight-decay part is untested. |
| Li et al., [2509.19189](https://arxiv.org/abs/2509.19189), 2025-09 | Theory for kernel regression: the schedule enters the loss through one convolution in an intrinsic time; flat-then-decay beats pure decay. | functional scaling law (form in the paper) | **untested** as a formula; its ranking matches the table. |
| Wang et al., [2505.07796](https://arxiv.org/abs/2505.07796), 2025-05 | The annealing law extended to continued pretraining on new data. | form in the paper | **untested.** No change of data in these runs. |
| Riabinin et al., [2602.05813](https://arxiv.org/abs/2602.05813), 2026-02; Topollai et al., [2609.33041](https://arxiv.org/abs/2609.33041), 2026-09 | Warmup follows from the curvature early in training; a higher peak calls for a longer warmup. | none | **untested.** 1,139 of 1,163 runs have the same 20-step warmup. |

Not opened in this search: Defazio et al. [2405.15682](https://arxiv.org/abs/2405.15682) (training with no
schedule). Abstracts read on arxiv.org on 2026-11-27, except the last row and Hägele, Wen, Dremov, Hu and
Bergsma, which were read by the search agent and by a second session the same week.

## Compare against

1. **Chinchilla (Hoffmann et al. 2022):** 0.1471.
2. **The annealing law (Tissue et al. 2024):** 0.1811 in the form of `literature/checks/annealing_law.py`.
3. **The multi-power law (Luo et al. 2025):** not scored yet. Scoring it is the first task here.

The number to beat is our own `lr_area`, 0.0839.

## What nobody has answered

- **One formula over width and schedule together.** The published laws are fitted per model; none found
  has width in it. Our best formula is 44 times the floor, the widest gap in the repo.
- **The best peak inside a schedule law.** The area laws have no optimum in the learning rate. A law
  that keeps the area clock and has a best peak is not published as far as this search found.
- **The minimum learning rate.** Papers say "to zero" or "to 10%". None found gives the loss as a
  function of the end value; it is the worst slice of our best formula (0.1269).
- **Muon.** Every schedule paper found uses Adam or SGD. Whether the area laws hold under Muon is open.

## Searches run (2026-11-27)

One search agent, all years and December 2025 to November 2026, 14 papers returned; 6 abstracts read
again on arxiv.org. Queries: scaling law learning rate annealing final loss; multi-power law loss curve
prediction learning rate schedule; 2026 pretraining learning rate schedule final loss formula cooldown;
2026 loss prediction across learning rate schedules area under learning rate curve. Seen and not opened:
2603.16127 (in the question 1 file), 2602.03702.
