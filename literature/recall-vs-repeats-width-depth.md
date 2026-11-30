# Recall vs repeats, width and depth

Question 3 of [TREE.md](../TREE.md). Data: the `bits_by_k` probe at the end of every run in the run table
(24,725 runs; 1,484 of the clean protocol show 64 facts 1, 2, 4, ..., 128 times). No problem folder on
main yet. Searched 2026-11-27. Format and status values: [README.md](README.md).

**Short version.** Published: memorization grows log-linearly with the number of duplicates and with model
size (Carlini 2022), a model holds about 2 to 3.6 bits per parameter when facts are shown about 1,000
times (Allen-Zhu and Li 2024, Morris 2025), and recall is a sigmoid of size and frequency (Smith 2026).
No paper found sweeps the repeat count from 1 to 128 at several widths and depths and fits one formula.
On our clean runs the log-linear form holds and the sigmoid adds nothing
(`python3 literature/checks/first_looks.py recall-fit`):

| Formula for the bits left of a fact (chance is about 40) | Constants | Held-out error |
|---|---|---|
| constant | 1 | 6.40 bits |
| a + b ln k | 2 | 6.23 |
| a + b ln k + c ln size (Carlini) | 3 | 4.84 |
| B × sigmoid(a + b ln k + c ln size) (Smith) | 4 | 4.82 |
| a + b ln k + c ln size + d ln k × ln size | 4 | 4.76 |

k = times the fact was shown, size = width² × layers. Fitted on half of the 1,484 runs, error on the other
half. Not a score of `core/score.py`: there is no problem folder and no noise floor yet.

## Published claims

| Paper | Claim | Formula | Status on our runs |
|---|---|---|---|
| Carlini et al., [2202.07646](https://arxiv.org/abs/2202.07646), 2022-02 | Memorization grows log-linearly with model capacity, with the number of duplicates of an example and with the length of the prompt. | log-linear in each | **confirmed by our runs** for duplicates and size: each doubling of the repeats removes 0.61 bits, each doubling of the size 1.46 bits; the error falls from 6.40 to 4.84 bits. Inside one run a square root of k fits slightly better than ln k (0.78 against 0.86 bits, `first_looks.py repeats`). |
| Smith et al., [2605.18732](https://arxiv.org/abs/2605.18732), 2026-05 | Recall is a sigmoid of a weighted sum of ln(parameter count) and ln(topic frequency); the two explain 60% of the variance over 16 models. | sigmoid(a + b ln N + c ln frequency) | **confirmed by our runs**, with no gain over the plain log-linear form (4.82 against 4.84 bits). Our runs store at most half of the bits, so they sit on one side of the sigmoid. |
| Kandpal et al., [2202.06539](https://arxiv.org/abs/2202.06539), 2022-02 | A sequence that is in the training set 10 times is generated about 1,000 times more often than one that is there once. | superlinear in the count | **contradicted** at this scale: 10 times more repeats makes a fact 2 times more likely at width 64 (1.1 bits) and 16 times at width 1024 (4.0 bits). Different measure (whole generated sequences in large models). |
| Kandpal et al., [2211.08411](https://arxiv.org/abs/2211.08411), 2022-11 | Accuracy on a fact question rises with the number of pretraining documents about it; larger models do better on rare facts. | none in the abstract | **confirmed by our runs** in direction: same result as the Carlini row. |
| Allen-Zhu and Li, [2404.05405](https://arxiv.org/abs/2404.05405), 2024-04 | A language model stores 2 bits of knowledge per parameter when each fact is shown about 1,000 times; with fewer exposures it stores less. | 2 bits per parameter | **untested.** Our 64 facts hold about 2,600 bits, far below 2 bits per parameter of any model here, and repeats stop at 128. Our runs measure too few exposures, not a full model. |
| Morris et al., [2505.24832](https://arxiv.org/abs/2505.24832), 2025-05 | Models memorize until a capacity of about 3.6 bits per parameter is full, then start to generalize. 500K to 1.5B parameters. | 3.6 bits per parameter | **untested**, for the same reason. |
| Basareh et al., [2610.34553](https://arxiv.org/abs/2610.34553), 2026-10 | The number of random facts a transformer can hold grows exponentially with its width (the smallest width for N facts grows as ln N), and less than linearly with depth at fixed width. | minimum width = a + b ln N | **untested.** The number of facts is fixed at 64 here, and the wide models are the deep ones. |
| Nichani et al., [2412.06538](https://arxiv.org/abs/2412.06538), 2024-12 | A one-layer transformer recalls all facts when its attention or its feed-forward parameters grow linearly with the number of facts. Theory. | parameters ∝ facts | **untested.** |
| Ravfogel et al., [2605.12426](https://arxiv.org/abs/2605.12426), 2026-05 | For random one-to-one facts an embedding width that grows as ln(number of facts) is enough; linear growth is not needed. Theory and small experiments. | width ∝ ln N | **untested.** |
| Chen et al., [2603.21658](https://arxiv.org/abs/2603.21658), 2026-03 | The memorization rate is log-linear in model size across four model series. | log-linear in size | **confirmed by our runs** (the c ln size term of the Carlini row). |
| Tirumala et al., [2205.10770](https://arxiv.org/abs/2205.10770), 2022-05 | Larger models memorize faster. | none | **confirmed by our runs** in direction: facts shown 128 times leave 33.3 bits at width 64 and 19.6 at width 1024. |
| Chang et al., [2406.11813](https://arxiv.org/abs/2406.11813), 2024-06 | Each exposure raises the probability of a fact a little, and forgetting between exposures takes part of it back. | none | **untested.** The probe is read at the end of the run, so learning in the window and forgetting after it are mixed. |
| Wei et al., [2510.19811](https://arxiv.org/abs/2510.19811), 2025-10 | Memorization is set by how often a text appears relative to the size of the corpus; inserted text with no later exposure is forgotten. 1B and 8B models. | none | **untested** for corpus size (one corpus here). The forgetting half is question 1. |

Background, no claim to score: Li et al. [2604.24827](https://arxiv.org/abs/2604.24827) (parameter count
estimated from the facts a model knows), Vural et al. [2603.15923](https://arxiv.org/abs/2603.15923)
(one-layer recall theory). Abstracts read on arxiv.org on 2026-11-27.

## Compare against

1. **Carlini et al. 2022, log-linear in duplicates and size:** 4.84 bits held-out.
2. **Smith et al. 2026, sigmoid of size and frequency:** 4.82 bits.
3. **Allen-Zhu and Li 2024, 2 bits per parameter at 1,000 exposures:** the ceiling to state whenever the
   number of facts or the repeats grow.

A new formula has to beat 4.76 bits (log-linear with one interaction term) on the same split, and say how
much of the rest is noise, which needs repeated runs that the table does not mark yet.

## What nobody has answered

- **Recall against the exact repeat count, 1 to 128, at several widths, as one formula.** The papers
  give a direction or a capacity. None found fits repeats and size together on controlled repeats.
- **Width and depth apart.** Basareh et al. report it for the number of facts a model can hold, not for
  recall per repeat. In our clean runs the two move together, so new runs are needed.
- **Do repeats help more in larger models?** Here the interaction term is −0.29 bits per unit of
  ln k × ln size and cuts the error by 0.08 bits. No paper found reports it.
- **Facts shown once read better than facts shown twice** at every width (35.7 against 37.0 bits at
  width 64). Not explained; check how the probe treats single facts before building on it.
- **Recall as learning minus forgetting.** No formula found joins the repeats inside the window with the
  learning-rate sum after it (question 1).

## Searches run (2026-11-27)

One search agent, all years and December 2025 to November 2026, 14 papers returned; 12 abstracts read
again on arxiv.org. Queries: knowledge capacity bits per parameter 1000 exposures; how much do language
models memorize; factual recall capacity transformer width depth exposures 2026; associative memories
factual recall parameter count; memorization number of duplicates log-linear; depth versus width
memorization bits per parameter; repeated facts pretraining frequency model size 2026. Seen and left out:
2506.09099, 2508.18609, 2605.10640.
