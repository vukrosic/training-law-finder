AI draft, not checked by a person.

# Which training rules survive predictions written before the runs? (working title)

**Finding (placeholder):** [N] of 7 rules about small language models kept their predictions on [M] runs whose
results did not exist when the predictions were written; [the clock of forgetting / the best learning rate
against width] [held / failed].

Status (2026-12-01): the runs stopped on 2026-11-27 before grids 1-3 finished. Score 2 is not computed and every
result table below is empty.

Draft skeleton, 2026-11-27. Result tables are filled by `python3 drafts/prereg-claims/score.py` once grids 1-3
finish. Every number in brackets is a placeholder.

## Abstract

We listed 34 claims about how small language models train, forget facts and respond to the learning rate,
each found in our existing table of small-scale runs. For seven of them, we froze a formula, its
constants and a kill line before [252] new runs were trained, then compared. The new runs vary width (64 to
1024), depth (2 to 12 layers), learning rate before and after a block of facts, and how often a fact is
seen. [N] claims survived. The strongest result: [one number, e.g. "one learning-rate sum predicted the share
of facts kept with R² 0.xx on runs it never saw"]. [The claim that failed and by how much.] All runs are small
scale: widths 64 to 1024, 2 to 12 layers, 1,024 to 4,000 steps, one optimizer (Muon), one text dataset.
Predictions, kill lines and the scoring script are public, so every number can be checked against a file
frozen before the data.

**In simple words.** [3-5 sentences, no jargon, one everyday example: like writing down a weather forecast
before the day, then grading it. We did that for rules about how AI models learn and forget.]

## 1. Method

### 1.1 Where the 34 claims came from

The claims list ([CLAIMS.md](../../CLAIMS.md)) was built from the run table in `data/llm/` and the four
problem folders. Each claim comes from one of three sources: matched pairs (two runs that differ in one
setting), held-out formula fits (score 1 in `problems/`), or a posted result (the draft forgetting paper and
the direction tree). Each claim states a number boldly enough to fail, a test, and a backup formula. A
literature check against 77 papers ([literature/papers.jsonl](../../literature/papers.jsonl)) marks each claim
new, partly known or known. They are ranked by strength of evidence.

### 1.2 What was frozen, and when

Three grids were queued to test the claims they can reach:

| grid | runs | what varies | claims |
|---|---|---|---|
| 1 window-lr | 128 | learning rate while the facts are shown, and after them; width; 1,024 or 2,048 steps | C06, C10 (C03 not reachable) |
| 2 lr-width-depth | 160 | 8 peak learning rates × widths 64-1024 × 2, 4, 8, 12 layers | C01, C06, C09, C10, C11, C26 |
| 3 repeats-width-depth | 54 | 360, 1,440 or 5,760 facts × widths 64-1024 × 2-12 layers | C01, C28 |

At 17:40 SGT on 2026-11-27 (commit ab04aec), before any run of grids 1 and 3 and before 70 runs of grid 2
had a result, we wrote one prediction for every pending run and every learning-rate sweep. Formulas fitted
on older data were frozen at that time (`prereg/frozen-2026-11-27.json`); the forgetting formula `end_z2`
was frozen the day before. No grid result was read by any fit. Each claim also got a kill line: the observed
value that ends it ([prereg/README.md](../../prereg/README.md)).

Score 2 predictions: prereg/grids-2026-11-27.jsonl, sha256 6c26db1f78692d0925336506de4c7b9d345188caffa8aa3a6b75055880f631c4, frozen 2026-11-27 17:40 SGT.

### 1.3 How results are scored

- **Score 2** for a claim is R² = 1 - Σ(observed - predicted)² / Σ(observed - mean)² over the frozen
  predictions whose run finished after the freeze, in the claim's own unit (kept, nats, bits, ln of the best
  peak). RMSE is reported next to it. Only tags in the prereg file count; that file holds only runs with no
  result at 17:40.
- **Survives?** is "yes" only if no kill line of that claim is crossed.
- kept is measured from the per-step fact trace (`facts_eval.gstep`): the share of the fact bits learned in
  the window that are still there at the last step. The best peak of a sweep is the vertex of a parabola in
  ln(peak) through the grid minimum and up to two neighbours on each side.
- Each setting was trained once.

## 2. Claim 1: one learning-rate sum predicts how much of a fact block is kept (C06, C10, C03)

[Claim. Figure: predicted against observed kept, grids 1 and 2. Number: score 2. Control: grid 1 changes the
window learning rate at a fixed sum after the window.]

<!-- table:C06 -->
| test | prediction | kill line | observed | survives? |
|---|---|---|---|---|
| kept RMSE, grid 2 | end_z2 | above 0.05 | | |
| kept RMSE, grid 1 | end_z2 | above 0.05 | | |
<!-- /table:C06 -->

<!-- table:C10 -->
| test | prediction | kill line | observed | survives? |
|---|---|---|---|---|
| median q, grid 1 | 1.284 | outside [0.9, 1.3] | | |
| median q, grid 2 | 1.284 | outside [0.9, 1.3] | | |
| median q at each width, grid 1 | 1.284 | any outside [0.9, 1.3] | | |
<!-- /table:C10 -->

<!-- table:C03 -->
| test | prediction | kill line | observed | survives? |
|---|---|---|---|---|
| batch and sequence terms | same as end_z2 | not tested: batch and sequence length are 64 in every run | | |
<!-- /table:C03 -->

## 3. Claim 2: depth lowers loss but does not change forgetting (C01)

[Claim. Figure: kept and loss against depth at each width. Number. Control: same width and learning rate.]

<!-- table:C01 -->
| test | prediction | kill line | observed | survives? |
|---|---|---|---|---|
| largest mean kept change per depth doubling, grid 2 | under 0.01 (end_z2 says +0.021) | above 0.01 at any width | | |
| deeper run has lower loss, grid 2 | 100% of pairs | under 90% of pairs | | |
| deeper run has lower loss, grid 3 | 100% of pairs | under 90% of pairs | | |
<!-- /table:C01 -->

## 4. Claim 3: the best learning rate falls with width, and the cost of missing it (C26, C11)

[Claim. Figure: loss against peak, one curve per width, best peaks against width on log axes. Number: the
exponent. Control: depth varies at each width.]

<!-- table:C26 -->
| test | prediction | kill line | observed | survives? |
|---|---|---|---|---|
| width exponent b | -0.64 (lr_area: -1.13) | outside [-0.85, -0.45] | | |
| depth exponent c | 0 (lr_area: +0.02) | above 0.226 in size | | |
| median ratio of best peak to the -0.64 line | 1 | above 1.5 | | |
<!-- /table:C26 -->

<!-- table:C11 -->
| test | prediction | kill line | observed | survives? |
|---|---|---|---|---|
| largest gap between the median 2x-high and 2x-low costs at one width | about 0 | above 0.01 | | |
| Spearman correlation of curvature with width | above 0 | at or below 0 | | |
<!-- /table:C11 -->

## 5. Claim 4: recall is log-linear in repeats and model size (C28)

[Claim. Figure: bits against repeats, one line per width. Number: the slope. Control: number of facts fixed
within each line.]

<!-- table:C28 -->
| test | prediction | kill line | observed | survives? |
|---|---|---|---|---|
| repeats slope (bits per doubling) | -0.61 (older runs: -2.19) | outside [-0.8, -0.4] | | |
| repeats × size term, leave-one-width-out RMSE | no gain | lower RMSE with the term | | |
<!-- /table:C28 -->

## 6. Score 2 by claim

<!-- table:score2 -->
| claim | quantity | formula | runs | R² | RMSE |
|---|---|---|---|---|---|
<!-- /table:score2 -->

## 7. Limits

All runs are small scale: widths 64 to 1024, 2 to 12 layers, 1,024 to 4,000 steps. One optimizer (Muon), one
text dataset (FineWeb), batch and sequence length fixed at 64 in grids 1 and 2. `end_z2` was fitted on 3 to
12 layers; grid 2 also has 2 layers. The C28 fit used widths up to 512; grid 3 goes to 1024. [Where each
failed claim fails.]

## 8. Closest work

[One line per claim: the closest paper and what differs. Paper ids from CLAIMS.md.]

## Appendix

- C09 (final loss from the learning-rate area): lr_area against chinchilla_lr on the 70 pending grid 2 runs.

<!-- table:C09 -->
| test | prediction | kill line | observed | survives? |
|---|---|---|---|---|
| val_loss RMSE, lr_area against chinchilla_lr | lr_area lower | lr_area not lower | | |
<!-- /table:C09 -->

- Every setting and every run: the grid job files and `prereg/grids-2026-11-27.jsonl`.
