# Best learning rate vs width and depth under Muon

Question 5 of [TREE.md](../TREE.md). Data: 131 learning-rate sweeps in the run table, 97 with the best
value inside the grid, 11 pairs of width and depth (widths 32 to 384). No problem folder: 97 measured
values, 200 are needed. Searched 2026-11-27. Format and status values: [README.md](README.md).

**Short version.** The published work is about rules that make the best learning rate stay the same
when the model grows (muP and its versions for Muon, 6 papers since December 2025). They give scaling
rules for layers, not a measured exponent. No paper found reports, as a number, how the best Muon
learning rate moves with width or depth in a plain transformer with no such rule. In our sweeps it moves:
the best peak falls about as width^−0.64, and the learning-rate term of the final-loss formula gives
width^−0.67 on other runs. Depth shows no clear effect.

Best peak per width and depth (`python3 literature/checks/first_looks.py best-lr`):

| Width | Layers | Sweeps | Best peak, geometric mean |
|---|---|---|---|
| 32 | 2 | 5 | 0.0171 |
| 48 | 3 | 4 | 0.0155 |
| 64 | 3 | 37 | 0.0125 |
| 64 | 6 | 15 | 0.0106 |
| 96 | 3 | 3 | 0.0080 |
| 128 | 3 | 13 | 0.0080 |
| 128 | 6 | 13 | 0.0080 |
| 256 | 6 | 2 | 0.0048 |
| 384 | 7 | 1 | 0.0033 |

The grids were centered differently per width, so this is a first look, not a controlled test.

## Published claims

| Paper | Claim | Formula | Status on our runs |
|---|---|---|---|
| Qiu et al., [2512.05620](https://arxiv.org/abs/2512.05620), 2025-12 | For Muon, SOAP and Shampoo, scaling the learning rate by muP improves transfer over width, but the best learning rate still drifts at finite width; blocking and explicit spectral normalization reduce the drift. Weight decay scaled as 1/width is near the best. 190M to 1.4B parameters. | weight decay ∝ 1/width; no learning-rate exponent in the abstract | **confirmed by our runs** in direction: the best peak is not constant in width (0.0125 at width 64, 0.0048 at 256). Our trainer's layer scaling is not the paper's, so the size of the drift cannot be compared. The weight-decay rule is untested. |
| Ren et al., [2603.28743](https://arxiv.org/abs/2603.28743), 2026-03 | With weights kept on a sphere and Muon, one base learning rate transfers over width, depth, tokens and the number of experts; the best learning rate follows a power law in the amount of data with exponent 0.32. | best lr ∝ data^0.32 (sign and form in the paper) | **untested.** 940 of the 1,163 final-loss runs have the same number of steps, and the sweeps do not vary the tokens. |
| Wu et al., [2602.07494](https://arxiv.org/abs/2602.07494), 2026-02 | Under a maximal-update rule the best learning rate falls with the effective depth of the network as a power law. Optimizer not named in the abstract. | best lr ∝ depth^(−3/2) | **contradicted** at this scale for Muon: from 3 to 6 layers the best peak goes from 0.0125 to 0.0106 at width 64 and stays 0.0080 at width 128; a −3/2 law predicts a fall to 35%. Two depths only, first look. |
| Xu et al., [2603.09952](https://arxiv.org/abs/2603.09952), 2026-03 | Theory: Muon's smoothness constant can grow as the square root of the width in the worst case; row-normalized optimizers do not have this. Gives width-aware learning-rate rules that contain muP. | worst case O(√width) | **untested** as a mechanism. A learning rate that has to fall with width is what the worst case predicts; our exponent is −0.64. |
| Gupta et al., [2602.20937](https://arxiv.org/abs/2602.20937), 2026-02 | muP rules derived from spectral conditions for Muon, Shampoo, Sophia and others; with them the learning rate transfers over width with no tuning. | rules in the paper | **untested.** No run uses these rules. |
| Zheng et al., [2603.00541](https://arxiv.org/abs/2603.00541), 2026-02 | One spectral rule for width and depth together; for blocks with two or more transformations the CompleteP-style rule gives stable transfer in GPT-2 style models. | rules in the paper | **untested.** |
| Pot et al., [2611.15291](https://arxiv.org/abs/2611.15291), 2026-11 | For constrained spectral optimizers (Scion, a relative of Muon) the residual branch scaled by 1/depth lets the learning rate transfer over depth. | residual branch × 1/L | **untested.** No run scales the residual branch. |
| Essential AI, [2505.02222](https://arxiv.org/abs/2505.02222), 2025-05 | Muon with muP transfers hyperparameters; a telescoping search corrects the remaining error. Up to 4B parameters. | none | **untested.** |
| Liu et al., [2502.16982](https://arxiv.org/abs/2502.16982), 2025-02 | Muon scales to large models once weight decay is added and the update of each matrix is scaled by its shape. | update × 0.2 √max(out, in) (in the paper) | **untested** as a transfer rule. This scale is one of the Muon rules in our trainer; check which rule the sweeps used before comparing exponents. |
| Everett et al., [2407.05872](https://arxiv.org/abs/2407.05872), 2024-07 | Every parameterization, not only muP, can transfer the learning rate when the per-layer exponents are right; measured for SGD, Adam and Adafactor up to 26.8B parameters. | per-layer exponents (in the paper) | **untested**: no Muon in the paper, no per-layer learning rates in our sweeps. |
| Ghosh et al., [2512.22768](https://arxiv.org/abs/2512.22768), 2025-12 | Theory of when transfer of the best hyperparameters over width is fast enough to be useful. | none | **untested.** |
| Our `width_bowl`, [formulas/width_bowl.py](../problems/final-loss/formulas/width_bowl.py), 2026 | In the final-loss runs the best peak falls about as width^−0.67 and a wrong learning rate costs more in a larger model. | bowl center ∝ width^−0.67 | **confirmed by our runs**: score 0.1041 on final-loss, and −0.64 from the 97 sweeps above. |

Background, read by the search agent only: Yang et al. [2310.17813](https://arxiv.org/abs/2310.17813)
(spectral condition for feature learning), Yang et al. [2310.02244](https://arxiv.org/abs/2310.02244)
(depth rules for SGD and Adam), Crawshaw et al. [2510.09827](https://arxiv.org/abs/2510.09827) (Muon is
sensitive to the learning rate). Abstracts of the 11 papers in the table read on arxiv.org on 2026-11-27.

## Compare against

1. **Qiu et al. 2025:** the drift of the best learning rate under muP for Muon. A new result has to say
   which layer scaling the runs use and whether the drift is the same thing.
2. **Liu et al. 2025:** the update scale 0.2 √max(out, in). A measured exponent means little without
   saying whether this scale is on.
3. **Wu et al. 2026:** best lr ∝ depth^(−3/2), the only numeric depth law found.

Our own number to compare with: width^−0.64 from sweeps and width^−0.67 from the final-loss fit.

## What nobody has answered

- **A measured exponent of the best Muon learning rate against width, with no transfer rule applied.**
  The papers show curves that line up or drift. None found states the number.
- **Depth under Muon.** One numeric law exists and it is not for Muon. Here depth shows no clear
  effect, from 28 and 26 sweeps at two widths.
- **Width and depth in one controlled sweep, for Muon and Adam side by side.** The 120 `muscale` runs
  are the start of it (five sizes).
- **How wide the bowl is.** How much loss a learning rate 2 times off costs, against model size. Our
  final-loss fit says more for larger models; no paper found gives a formula.

Before any formula search this question needs runs: the same learning-rate grid at every width and depth,
and 200 measured best values.

## Searches run (2026-11-27)

One search agent, all years and December 2025 to November 2026, 14 papers returned; 11 abstracts read
again on arxiv.org. Queries: Muon optimal learning rate width scaling exponent; hyperparameter transfer
matrix-preconditioned optimizers Muon learning rate depth width 2026; depth-muP learning rate scaling
with depth Muon 2026; Muon learning rate scaling with model width depth 2026 peak learning rate transfer.
Seen and not opened: 2409.19913, 2502.07529, 2405.14813, 2203.03466, 2407.17465, 2409.20325, 2601.01306,
2606.04058. Left out: 2605.26459 (a clipped Muon; no learning-rate rule in the abstract).
