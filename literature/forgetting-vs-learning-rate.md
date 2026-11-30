# Forgetting vs learning rate, during and after the fact window

Question 1 of [TREE.md](../TREE.md). Problem folder: [problems/forgetting](../problems/forgetting/) (375 frozen
runs, floor 0.0126, best formula then end_z2 0.0441, now end_z2_wd 0.0411, constant guess 0.2177). Searched 2026-11-27. Format and status
values: [README.md](README.md).

**Short version.** Three things are published and tested here: forgetting follows a power law in steps
(Chang 2024), forgetting is faster than the cumulative weight decay (Bordt 2025), and the clock of
forgetting is the size of the updates, not the step count (Feng 2026, and our draft). No paper found gives a
formula for the share of facts kept as a function of the learning-rate schedule. The 2026 papers on
learning rate and forgetting are about fine-tuning after pretraining and give no formula.

## Published claims

| Paper | Claim | Formula | Status on our runs |
|---|---|---|---|
| Chang et al., [2406.11813](https://arxiv.org/abs/2406.11813), 2024-06 | After a fact is shown, the model forgets it as a power law in the training steps that follow. | kept falls as a power of the steps since the fact | **contradicted** as the clock. With steps as the clock the shape scores 0.2119, the constant guess 0.2177, the same shape on the learning-rate sum S 0.1507. `python3 core/score.py forgetting literature/checks/steps_clock.py` |
| Chang et al., same paper | The shape of the fall is a power law, not an exponential. | 1 / (1 + (r x)^q) | **confirmed by our runs** on the S clock: 9.9 points error inside the runs, a plain exponential 13.9. `python3 literature/checks/curve_shapes.py` |
| Chang et al., same paper | A larger batch makes the model forget more slowly. | none | **untested.** The frozen runs have batch 64 and a few rows at 96. A batch term is in the known list of [agents/novelty.md](../agents/novelty.md); its direction was not compared with this claim. |
| Bordt et al., [2410.03249](https://arxiv.org/abs/2410.03249), 2024-10 (ICML 2025) | Forgetting of a seen example is faster than the cumulative weight decay, so the cumulative weight decay is an upper bound on what is left. | kept ≤ product over later steps of (1 − lr × wd) | **confirmed by our runs** as a bound: it holds in all 110 runs with weight decay. **Contradicted** as a prediction: score 0.8012, worse than the constant guess. `python3 core/score.py forgetting problems/forgetting/formulas/cum_wd.py` |
| Bergsma et al., [2509.25380](https://arxiv.org/abs/2509.25380), 2025-09 (ICLR 2026) | How well the final model keeps a batch depends on when the batch was shown, and that curve can be predicted before training from the moving-average weights that the optimizer gives each update (timescale 1 / (lr × wd)). | weight of the update at step t = lr_t × wd × product over later steps of (1 − lr × wd) | **untested.** Made for Adam with decoupled weight decay at 111M to 3.9B parameters; our runs use Muon and 265 of 375 have no weight decay. The open idea kept = exp(−wd × S) / (1 + (r S)^q) is its nearest form here. |
| Wang and Aitchison, [2405.13698](https://arxiv.org/abs/2405.13698), 2024-05 | With decoupled weight decay the weights are a moving average of recent updates with timescale 1 / (lr × wd), and the best timescale is about constant in epochs. | timescale = 1 / (lr × wd) | **untested** on the 110 weight-decay runs. A plain exponential in S fits worse than a power law (13.9 against 9.9 points), which is the no-weight-decay case only. |
| Feng et al., [2601.03938](https://arxiv.org/abs/2601.03938), 2026-01 | Model time should be counted in the size of the optimizer updates, not in steps; forgetting then follows a human-style forgetting curve. Models of 0.6B to 13B parameters, continual learning with replay. | none in the abstract | **confirmed by our runs.** Under Muon the update size per step follows the learning rate, so the sum of the learning rate S is this clock. S beats steps: 0.1507 against 0.2119 at the end of the run, 9.9 against 14.5 points inside the runs. |
| Marek et al., [2605.26097](https://arxiv.org/abs/2605.26097), 2026-05 | A lower learning rate reduces forgetting but needs many more steps to learn the new data; a model near its capacity overwrites old knowledge at any learning rate. | none | **confirmed by our runs** for the first half: when only the schedule differs, the run with the lowest S keeps the most in 107 of 107 groups ([NEXT-STEPS.md](../drafts/forgetting-rules/NEXT-STEPS.md), check 5). The capacity half is untested. |
| Tirumala et al., [2205.10770](https://arxiv.org/abs/2205.10770), 2022-05 | Larger language models memorize faster and forget less during training. | none | **confirmed by our runs** for widths 64 to 512: the S at which half of the fact bits are left rises from 0.087 to 0.54. Widths 768 and 1024 fall back to 0.28 and 0.25, with 6 runs each. `python3 literature/checks/curve_shapes.py` |
| Jagielski et al., [2207.00099](https://arxiv.org/abs/2207.00099), 2022-06 | Examples seen early in training are forgotten by the end; examples seen late are kept. | none | **confirmed by our runs.** In 83 pairs of runs that differ only in the fact window, the late window keeps more in 83 of 83 (mean share kept 0.356 against 0.106). At equal S this is untested. |
| Singh et al., [2503.02844](https://arxiv.org/abs/2503.02844), 2025-03; Ibrahim et al., [2403.08763](https://arxiv.org/abs/2403.08763), 2024-03 | Warming the learning rate up again for new data makes the model forget; a schedule that never restarts forgets less. | none | **untested.** The S formula predicts it (a restart adds S), but no restart runs are in the frozen data. |
| Wang et al., [2505.07796](https://arxiv.org/abs/2505.07796), 2025-05 (ICML 2025) | In continual pretraining the loss on the old domain is set by the sum of the learning rate and by how far it was annealed, plus a term for the change of data. | a loss law in the learning-rate area (form in the paper) | **untested** for facts. It is a formula for validation loss, not for the share of facts kept. It is the reason "the sum of the learning rate is the clock" is not new for loss. |
| Rofin et al., [2604.13627](https://arxiv.org/abs/2604.13627), 2026-04 | Decaying the learning rate in pretraining makes the model sharper, and a sharper model forgets more in later fine-tuning. | none | **untested.** No fine-tuning runs. |
| Yano et al., [2603.16127](https://arxiv.org/abs/2603.16127), 2026-03 | Pretraining with warmup and a flat learning rate, no decay, gives better models after fine-tuning than cosine or linear decay, at 1B and 8B parameters. | none | **untested.** No fine-tuning runs. |
| Watts et al., [2605.02105](https://arxiv.org/abs/2605.02105), 2026-05 | Sharpness-aware pretraining, a larger pretraining learning rate and a shorter decay each cut forgetting after post-training, by up to 80% at 20M to 150M parameters. | none | **untested.** No fine-tuning runs. |
| Kalajdzievski, [2401.05605](https://arxiv.org/abs/2401.05605), 2024-01 | In adapter fine-tuning, forgetting grows as a shifted power law in the number of update steps and in the number of trained parameters. | shifted power law (fitted form in the paper) | **untested.** No fine-tuning runs. Question 7 of the tree. |
| Pagliardini et al., [2409.03137](https://arxiv.org/abs/2409.03137), 2024-09 | An optimizer that also keeps a slow moving average of old gradients slows forgetting during training. | none | **untested.** No such optimizer in the runs. |
| Liao et al., [2410.17018](https://arxiv.org/abs/2410.17018), 2024-10 | Forgetting happens inside pretraining, and loss on old text hides it; measures of entity memory show it. | none | **untested.** No claim to score; it supports measuring facts, as our runs do. |
| Our draft, [Rules for How Language Models Forget Facts During Training](../drafts/forgetting-rules/), DOI 10.5281/zenodo.24575889, 2026 | Facts fade with S, the learning-rate sum after them; the share kept at the end is 1 / (1 + (r S)^q) with r and q set by width, peak, minimum learning rate, weight decay and schedule. | `end_z2`, 10 constants | **confirmed by our runs**: score 0.0441, 3.5 times the floor. Every result in "Known for the forgetting problem" of [agents/novelty.md](../agents/novelty.md) counts as known. |

All abstracts were read on arxiv.org on 2026-11-27. "Formula: none" means the abstract gives none.

## Compare against

New work on this question is scored on the same 375 runs and the same split as these three.

1. **Chang et al. 2024, power law in steps.** Score 0.2119 (`literature/checks/steps_clock.py`), and
   0.1507 with S as the clock (`problems/forgetting/formulas/lr_clock.py`, 2 constants).
2. **Bordt et al. 2025, cumulative weight decay.** Score 0.8012 (`problems/forgetting/formulas/cum_wd.py`).
   The result to beat on the 110 weight-decay runs, where our best formula loses 12.1 points when weight
   decay is held out.
3. **Bergsma et al. 2026, moving-average weights.** Not scored yet. Scoring it is the first task for
   anyone who works on weight decay here.

The number to beat overall is our own `end_z2_wd`, 0.0411 (end_z2 times the weight-decay factor, merged after this file was written).

## What nobody has answered

- **The learning rate while the facts are shown.** No paper found relates the share kept to the learning
  rate inside the fact window apart from the learning rate after it. It is not a column in the frozen data yet.
- **Weight decay under Muon.** Bordt and Bergsma are for Adam with decoupled weight decay. No formula
  found for how weight decay and S combine under Muon.
- **Window position at equal S.** Late facts are kept more, in the papers and here. No paper found says
  whether that holds when the S after the facts is the same.
- **Pretraining and fine-tuning in one formula.** The 2026 papers tie the pretraining schedule to
  forgetting in fine-tuning through sharpness, with no formula. Our runs cannot test it (question 7).

## Searches run (2026-11-27)

One search agent, all years and December 2025 to November 2026, 12 papers returned; 15 abstracts read
again on arxiv.org. Queries: forgetting during pretraining learning rate; forgetting curve facts language
model pretraining; weight decay forgetting timescale; learning rate schedule catastrophic forgetting 2026;
continual pretraining learning rate re-warming; memorization forgetting training dynamics model size.
Seen in results and not opened: 2609.23916, 2605.20005, 2510.17776, 2605.30148.
