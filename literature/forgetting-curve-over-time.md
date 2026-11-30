# Forgetting curve over time vs width and learning rate

Question 2 of [TREE.md](../TREE.md). Data: the `kept` and `lr` columns of
[problems/forgetting](../problems/forgetting/) (375 runs, every reading after the fact window).  The
[forgetting-curve](../problems/forgetting-curve/) problem folder (1,283 runs, best clock_zb 0.0612) was
merged after this file was written. Searched 2026-11-27. Format
and status values: [README.md](README.md).

**Short version.** Published: the curve is a power law in steps (Chang 2024), model time is update size,
not steps (Feng 2026), wider networks forget less (Mirzadeh 2022, with papers against it). No paper found
fits a curve for facts in a language model with constants that depend on width and learning rate. On our
runs four shapes were scored (`python3 literature/checks/curve_shapes.py`): the clock matters more than the
shape.

| Shape, 2 constants per width | Error with steps as clock | Error with S as clock |
|---|---|---|
| power law, 1 / (1 + (r x)^q) | 14.5 points | 9.9 points |
| forgetting-curve style, 1 / (1 + r ln(1 + x/q)) | 14.4 | 9.8 |
| stretched exponential, exp(−(r x)^q) | 14.8 | 10.3 |
| exponential, exp(−r x), 1 constant | 18.5 | 13.9 |

Error is on every 16th reading of half of the runs, constants fitted on the other half, mean over the
seven widths. It is not the score of `core/score.py`. S is the sum of the learning rate since the window.

## Published claims

| Paper | Claim | Formula | Status on our runs |
|---|---|---|---|
| Chang et al., [2406.11813](https://arxiv.org/abs/2406.11813), 2024-06 | Forgetting of a fact is a power law in the training steps after it. | power law in steps | **contradicted** as the clock: 14.5 points with steps, 9.9 with S. **Confirmed** as the shape: a power law beats an exponential by 4.0 points on either clock. |
| Feng et al., [2601.03938](https://arxiv.org/abs/2601.03938), 2026-01 | Forgetting in language models follows a human-style forgetting curve when time is counted in the size of the optimizer updates. | none in the abstract | **confirmed by our runs**: the S clock (update size under Muon) cuts the error from 14.4 to 9.8 points. The logarithmic shape and the power law cannot be told apart here (9.8 against 9.9). |
| Wang and Aitchison, [2405.13698](https://arxiv.org/abs/2405.13698), 2024-05 | Old updates fade as a moving average, so what is left of them falls exponentially in the sum of lr × wd. | exp(−sum of lr × wd) | **contradicted** as the whole curve: an exponential in S misses by 13.9 points, the power law by 9.9. **Untested** as one factor next to the power law on the 110 weight-decay runs. |
| Bergsma et al., [2509.25380](https://arxiv.org/abs/2509.25380), 2025-09 (full text read) | The loss of a training batch under the final weights, as a function of when the batch was seen, is predicted from the optimizer's moving-average weight c of that batch and a power of the training fraction. The theory appendix (J.5) says the erosion of a batch is governed by the integral of learning rate × curvature over the rest of training, then replaces that integral by the fitted power t^m. 111M to 3.9B parameters, Adam with decoupled weight decay. | predicted loss(t) = 1 − c(t)^p × t^m; erosion ∝ ∫ from t to the end of lr(s) × h(s) ds | **untested** as a formula (it needs weight decay; 110 of 375 runs have it). It is measured at the end of training only, on ordinary text, with the training fraction as the fitted clock. See the check below. |
| Mirzadeh et al., [2110.11526](https://arxiv.org/abs/2110.11526), 2021-10 (ICML 2022) | Wider networks forget much less. Image tasks learned one after another. | none | **confirmed by our runs** for widths 64 to 512: the S at which half of the fact bits are left is 0.087, 0.17, 0.29, 0.57, 0.54 for widths 64, 128, 256, 384, 512. At 768 and 1024 it is 0.28 and 0.25 (6 runs each, 12 layers), so the trend is not confirmed above 512. |
| Tirumala et al., [2205.10770](https://arxiv.org/abs/2205.10770), 2022-05 | Larger language models forget less during training. | none | same numbers as the row above |
| Graldi et al., [2506.16884](https://arxiv.org/abs/2506.16884), 2025-06 | More width cuts forgetting only when it also cuts how much the features change; when features change as much at every width, width does not help. | theory, no closed form in the abstract | **untested.** Our runs have one way of scaling the weights with width. It is the published explanation to check for the fall at 768 and 1024. |
| Lee et al., [2407.00176](https://arxiv.org/abs/2407.00176), 2024-06 | Larger image networks do not forget less when classes arrive one by one. | none | **untested** in that setting. Our width result is the Mirzadeh row. |
| Kim et al., [2410.01380](https://arxiv.org/abs/2410.01380), 2024-10 (ICLR 2025) | The later in pretraining, the fewer memory sources the model uses, and the worse it learns and keeps new facts. | none | **untested.** In our runs late facts are kept more (0.356 against 0.106 in 83 matched pairs), but they also have less S after them; the two were not separated. |
| Kalajdzievski, [2401.05605](https://arxiv.org/abs/2401.05605), 2024-01 | In adapter fine-tuning, forgetting grows as a shifted power law in update steps. | shifted power law (form in the paper) | **untested.** No fine-tuning runs. |
| Bethune et al., [2502.06042](https://arxiv.org/abs/2502.06042), 2025-02 | Forgetting in fine-tuning follows laws across data amount and model size; mixing in 1% of pretraining data stops it. | form in the paper | **untested.** No runs show the facts again after the window, apart from one run that shows them to the end. |
| Wang et al., [2505.07796](https://arxiv.org/abs/2505.07796), 2025-05 (ICML 2025) | In continual pretraining the old-domain loss at any step follows from the learning-rate area and the annealing. | loss law (form in the paper) | **untested** for facts; it predicts loss. |
| Gu et al., [2607.26455](https://arxiv.org/abs/2607.26455), 2026-07 | Under repeated knowledge edits, the age of a memory is the number of later edits; a benchmark measures the decay. | none | **untested.** Editing, not training. |
| Our draft, [NEXT-STEPS.md](../drafts/forgetting-rules/NEXT-STEPS.md) check 4, 2026 | One set of constants does not fit both the end of the run and the readings inside it. | `end_z2` | **confirmed by our runs**: constants fitted on end points miss the 36,193 inside readings by 8.0 points; fitted on all readings 5.7, and the end error rises from 3.8 to 5.9. |

Background, no claim to score: Toneva et al. [1812.05159](https://arxiv.org/abs/1812.05159) (examples are
forgotten and learned again during one training run), Cao et al. [2305.09144](https://arxiv.org/abs/2305.09144)
(pretrained models keep new facts, models trained from zero do not), Harmon et al.
[2510.17776](https://arxiv.org/abs/2510.17776) (per-sample forgetting counted across post-training stages).
The agent could not confirm the arXiv id of Ramasesh et al., "Effect of Model and Pretraining Scale on
Catastrophic Forgetting" (ICLR 2022), so it is not in the table.

## Check, 2026-11-27: is "the learning-rate sum after the window as the clock of the whole curve" published?

**Partly.** Asked for a candidate formula (recall at every reading from the learning-rate sum after the
window, plus a term for a second fact window; 11 constants, score 0.0586 on the curve problem).

| Part of the claim | Published? | Where |
|---|---|---|
| What erodes old data is the learning rate summed over the rest of training | yes, as theory | Bergsma et al. 2509.25380, appendix J.5: erosion ∝ ∫ lr × curvature after the batch. They fit a power of the training fraction, not this integral. |
| A learning-rate sum is the clock of a whole curve | yes, for the loss | Tissue et al. [2408.11029](https://arxiv.org/abs/2408.11029) and Wang et al. 2505.07796: loss at every step from S1 = sum of the learning rate. Training loss and old-domain loss, not recall of facts. |
| Time for forgetting is the size of the updates, not steps | yes, as a replay rule | Feng et al. 2601.03938: "model time" = accumulated update size, used to time replay in fine-tuning. No curve is fitted. Under Muon the update size is the learning rate, so this is the same clock. |
| Recall of planted facts at every reading, fitted against the learning-rate sum after the window | not found | Chang et al. 2406.11813 fit steps. Bordt et al. 2410.03249 use the sum of lr × wd as a bound at the end. Already a first look in this file: the S clock cuts the error from 14.5 to 9.9 points. |
| A term for a second fact window | not found as a formula | Chang et al. describe gain per exposure and loss between exposures, without a formula in the learning-rate sum. |

So the clock is not a new idea and must be cited to Bergsma, Tissue and Feng. What is not published is the
fitted curve for facts: its shape in S, how its constants move with width, and the second-window term. A
write-up has to compare with Chang's power law in steps and with Bergsma's formula on the weight-decay runs,
and has to show the gain over this file's 2-constant power law in S. Searches for this check: two web
searches (cumulative or integrated learning rate, forgetting curve, facts, 2026) and the full text of
2509.25380, 2601.03938, 2505.07796, 2410.03249 and 2605.26097 on arxiv.org; the last has no such clock.

## Compare against

1. **Chang et al. 2024, power law in steps:** 14.5 points inside the runs.
2. **The same power law on the update-size clock (Feng et al. 2026; S under Muon):** 9.9 points.
3. **Our `end_z2` constants read inside the run:** 8.0 points, or 5.7 when fitted on all readings.

A new curve formula has to beat 5.7 points inside the runs without raising the end error above 3.8.

## What nobody has answered

- **How the constants of the curve depend on width and learning rate.** The papers give a shape or a
  direction. None found gives r and q as functions of width and peak learning rate for facts.
- **Why the half-life in S stops rising above width 512.** Depth changes together with width in these
  runs (12 layers at 768 and 1024), and there are 6 runs per width. Graldi et al. is the explanation to test.
- **One shape for the whole curve and the end.** Open in our own draft.
- **Power law or logarithm.** The two fit equally here. Longer runs (above 4,096 steps) would separate them.

## Searches run (2026-11-27)

One search agent, all years and December 2025 to November 2026, 12 papers returned; 8 abstracts read
again on arxiv.org. Queries: forgetting curve power law language model pretraining 2026; Ebbinghaus
forgetting curve large language models; scaling laws for forgetting fine-tuning; wide networks forget
less; model size catastrophic forgetting; continual pretraining learning rate area forgetting; half-life
of memorized facts after training; knowledge entropy decay pretraining. Seen and not opened: 2512.22337.
