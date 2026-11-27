# Directions: which problem to work on

When the user does not choose a problem, pick from this list, top first. Each entry says how strong the
direction is, why a new formula is likely, the open tasks, and the numbers to beat. Every open task is a
fair target under [novelty.md](novelty.md): it is listed as open, with no formula that fixes it. A paper that
closes one cites this file and says which task it answers. When a paper closes a task, move it to the
problem's "Known" list in novelty.md and put the formula in `problems/<problem>/known/` or on the leaderboard.

Slice numbers come from `python3 tools/novelty_check.py <problem> <best formula> --ablation <any>`: the
held-out RMSE when one value of that setting is left out in turn. Lower is better.

## 1. Forgetting (strong, the default)

**Predict:** the share of planted facts a model still knows at the end of training, from the model and
schedule settings. 375 frozen runs, widths 64 to 1024, 512 to 4,096 steps. [problems/forgetting](../problems/forgetting/).

**Current best:** end_z2, 10 constants, score 1 0.0441 (★ in the leaderboard; end_z3 has 0.0366 with 12
constants but fails the constants rule). **Floor:** 0.0126. The gap is 0.0315, more than twice the floor.

**Why promising:** one published paper (Zenodo DOI 10.5281/zenodo.24575889) found the clock, the learning-rate
sum after the facts, but its formula has known holes with large errors, listed below. Published formulas from
other groups score far worse here (cumulative weight decay: 0.8012). Each score run takes 2 s on a laptop.

**Open tasks:**

1. **Weight decay.** Held out one value at a time, end_z2 misses by 12.1 points (NEXT-STEPS.md check 3, which
   also holds out weight decay 0; novelty_check skips that group because it has 71% of the rows). With weight
   decay 0 held out the error is 33.8 points. Idea to test, from the moving-average view of Bergsma et al.
   (arXiv:2509.25380): kept = exp(-wd × S) / (1 + (r S)^q), weight decay acting next to the learning-rate sum
   S. Not tested by us.
2. **Window position.** The formula has no term for when the facts were shown. Window slice 0.1002 for end_z2
   and 0.1216 for end_z3; the published paper gives 8.5 points. Only window B is held out on that slice (A has
   275 of 375 runs), so it cannot pass gate 1B alone: a window term must win on width. The learning rate during
   the window is not a column: rebuild it from sched, steps, warmup, peak, min_lr_frac and fwlo/fwhi with the
   schedule code of `families/llm/testbed-facts-v1/env/train.py`. The 26 crw runs lack their restart settings.
3. **Minimum learning rate.** min_lr_frac slice 0.0553 for end_z2 and 0.0897 for end_z3: the end_z3 terms help
   on width but hurt here.
4. **The curve inside the run.** Fitted on end points, the error on readings inside the run is 8.0 points
   (NEXT-STEPS.md check 4). One formula for the whole curve is open.
5. **Peak learning rate at width 64.** The formula says a higher peak keeps more there; the runs show the
   opposite (NEXT-STEPS.md, schedule picker).

## 2. Final-loss (medium)

**Predict:** the final validation loss from the training settings. 1,163 frozen runs, widths 24 to 1024, 512 to
16,384 steps. [problems/final-loss](../problems/final-loss/).

**Current best:** lr_area, 12 constants, score 1 0.0839 (★). **Floor:** 0.0019. The best formula is about 44
times the floor away.

**Why promising:** the gap to the floor is the widest in the repo, and two published schedule laws are not
on the leaderboard yet. It is medium, not strong: there is no paper on these runs yet, and the closest
published laws (Chinchilla, the annealing law, the multi-power law) already cover the main terms, so a new
term has to beat them.

**Open tasks:**

1. **Large widths.** The largest errors are at widths 768 and 1024 (problem README).
2. **Minimum learning rate.** min_lr_frac slice 0.1269 for lr_area, its worst slice.
3. **Heads and sequence length.** Slices 0.1100 and 0.1106 for lr_area; no formula has a term for either.
4. **Schedule laws from the literature.** The annealing law (Tissue et al. 2024, arXiv:2408.11029) and the
   multi-power law (Luo et al. 2025, arXiv:2503.12811) are not on the leaderboard. Adding one as a published
   baseline is useful; beating it is a paper.

## Not ready yet

Do not pick these for a one-hour paper, even if the user asks: say what is missing and offer forgetting or
final-loss instead.

| Problem | What it lacks |
|---|---|
| Speedrun lm-tiny ([speedrun/](../speedrun/)) | It is a training competition, not formula discovery: every entry needs training runs (about 5 minutes each on an M4 MacBook), and there are no frozen runs to fit a formula on. Fits the 3-day version. |
| Speedrun world-model-tiny, rl-tiny | Not merged yet (open pull request 11), and also training competitions. |
| Post-training | No problem folder, no frozen runs and no scorer in the repo yet. |
| The 60 topics in IDEAS.md | No problem folder: they need frozen runs, a target and a scorer first. |
