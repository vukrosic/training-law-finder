# Open directions for a formula paper

Gaps that nobody has closed yet, per problem, with the number to beat. Each one is a fair target under
[novelty.md](novelty.md): it is listed as open, with no formula that fixes it. A paper that closes one cites
this file and says which item it answers. When a paper closes an item, move it to the problem's
"Known" list in novelty.md and add the formula to `problems/<problem>/known/` or the leaderboard.

Slice numbers come from `python3 tools/novelty_check.py <problem> <best formula> --ablation <any>`; they are
the held-out RMSE when one value of that setting is left out in turn.

## Forgetting

1. **Weight decay.** Held out one value at a time, end_z2 misses by 12.1 points (NEXT-STEPS.md check 3; that
   check also holds out weight decay 0, which novelty_check skips because it has 71% of the rows). With
   weight decay 0 held out the error is 33.8 points. Idea to test, from the moving-average view of
   Bergsma et al. (arXiv:2509.25380): kept = exp(-wd × S) / (1 + (r S)^q), weight decay acting on its own
   clock next to the learning-rate sum S. Not tested by us.
2. **Window position.** The formula has no term for when the facts were shown. Window slice 0.1002 for
   end_z2 and 0.1216 for end_z3; the published paper gives 8.5 points.
3. **Minimum learning rate.** min_lr_frac slice 0.0553 for end_z2, 0.0897 for end_z3: the end_z3 terms
   help on width but hurt here.
4. **The curve inside the run.** Fitted on end points, the error on readings inside the run is 8.0 points
   (NEXT-STEPS.md check 4). One formula for the whole curve is open.
5. **Peak learning rate at width 64.** The formula predicts that a higher peak keeps more there; the runs
   show the opposite (NEXT-STEPS.md, schedule picker).

## Final-loss

1. **Large widths.** The largest errors are at widths 768 and 1024 (problem README).
2. **Minimum learning rate.** min_lr_frac slice 0.1269 for lr_area, the worst of its slices.
3. **Heads and sequence length.** Slices 0.1100 and 0.1106 for lr_area; no formula has a term for either.
4. **Schedule-aware laws from the literature.** The annealing law (Tissue et al. 2024, arXiv:2408.11029)
   and the multi-power law (Luo et al. 2025, arXiv:2503.12811) are not on the leaderboard yet. Adding one
   as a published baseline is useful; beating it is a paper.
