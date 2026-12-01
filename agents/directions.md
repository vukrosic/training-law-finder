# Directions: which problem to work on

When the user does not choose a problem, pick from this list, top first. Every open task is an
**understanding question**: how does target T change with knob K? It is never a hunt for something that may
not exist, such as "the best learning rate". Every run ends with a result: the measured map of T against K,
the fitted formula, where it breaks, and which published claims these runs confirm, contradict or leave
untested. It becomes a paper only when a new formula passes the gates of [novelty.md](novelty.md); otherwise
it goes into the project notes (`work/paper-run/RESULT.md`), with no PDF.

**The question is a starting point.** The agent looks for relations and may change its question. When the
data points to a different or better relation (the error sits in another setting, or matched pairs on
another knob show a cleaner effect), it follows it, writes in its notes why, with the numbers, and adapts.
The questions below are where to start, not a contract.

Each task is a fair target under [novelty.md](novelty.md): it is listed as open, with no formula that fixes it.
A paper that answers one cites this file and says which question it answers. When a paper adds a formula,
move it to the problem's "Known" list in novelty.md and put the formula in `problems/<problem>/known/` or on
the leaderboard. A run without a paper may add one line under its question (the map numbers and what its best
candidate missed), on the student's yes.

The map for any knob, one command (about 2 s):

```bash
python3 tools/knob_map.py <problem> <knob> --formula <best formula>
```

Slice numbers come from `python3 tools/novelty_check.py <problem> <best formula> --ablation <any>`: the
held-out RMSE when one value of that setting is left out in turn. Lower is better.

## 1. Forgetting (strong, the default)

**Predict:** the share of planted facts a model still knows at the end of training, from the model and
schedule settings. 375 frozen runs, widths 64 to 1024, 512 to 4,096 steps. [problems/forgetting](../problems/forgetting/).

**Current best:** end_z2_wd, 10 constants, score 1 0.0411 (★ in the leaderboard; end_z3 has 0.0366 with 12
constants but fails the constants rule). **Floor:** 0.0126. The gap is 0.0285, more than twice the floor.

**Why promising:** one published paper (Zenodo DOI 10.5281/zenodo.24575889) found the clock, the learning-rate
sum after the facts, but its formula has known holes with large errors, listed below. Published formulas from
other groups score far worse here (cumulative weight decay: 0.8012). Each score run takes 2 s on a laptop.

**Open questions** (map numbers from `tools/knob_map.py forgetting <knob> --formula
problems/forgetting/formulas/end_z2.py`, 2026-11-27):

1. **How does the share kept change with weight decay?** Held out one value at a time, end_z2 misses by 12.1 points (NEXT-STEPS.md check 3, which
   also holds out weight decay 0; novelty_check skips that group because it has 71% of the rows). With weight
   decay 0 held out the error is 33.8 points. Idea to test, from the moving-average view of Bergsma et al.
   (arXiv:2509.25380): kept = exp(-wd × S) / (1 + (r S)^q), weight decay acting next to the learning-rate sum
   S. Pull request 15 (merged, `formulas/end_z2_wd.py`) already multiplies end_z2 by the product of (1 - lr × wd) over the steps
   after the facts, which is close to exp(-wd × S): score 1 0.0441 to 0.0411 with no new constant. Dropping the
   linear weight-decay and depth terms of that formula (8 constants, 0.0433) hurts the steps slice (0.0445 to
   0.0566) and the window slice (0.1004 to 0.1147), test run 2, 2026-11-27. So this factor is reported; what
   is open is why it misses at weight decay 1.0 and on the window. Map: matched pairs against weight decay 0 lose 0.025, 0.050 and 0.075 at weight decay 0.1,
   0.3 and 1.0; end_z2 predicts -0.112 at 1.0, too steep. Published claims to check: forgetting set by the
   cumulative weight decay (Bordt et al. 2025, `formulas/cum_wd.py`), the moving-average time scale
   1/(learning rate × weight decay) (Bergsma et al.), rule 5 of the published paper.
2. **How does the share kept change with when the facts were shown (window)?** The formula has no term for it. Window slice 0.1002 for end_z2
   and 0.1216 for end_z3; the published paper gives 8.5 points. Only window B is held out on that slice (A has
   275 of 375 runs), so it cannot pass gate 1B alone: a window term must win on width. The learning rate during
   the window is not a column: rebuild it from sched, steps, warmup, peak, min_lr_frac and fwlo/fwhi with the
   schedule code of `families/llm/testbed-facts-v1/env/train.py`. The 26 crw runs lack their restart settings.
   Map: window B keeps 0.224 more than A in 123 matched pairs; end_z2 predicts 0.204. Published claim to check:
   rule 6 of the published paper (later facts kept more, the direction only).
3. **How does the share kept change with the minimum learning rate (min_lr_frac)?** min_lr_frac slice 0.0553 for end_z2 and 0.0897 for end_z3: the end_z3 terms help
   on width but hurt here. Published claim to check: lower learning rate after the facts keeps more.
4. **How does the share kept change during the run, step by step?** Fitted on end points, the error on readings inside the run is 8.0 points
   (NEXT-STEPS.md check 4). One formula for the whole curve is open.
5. **How does the share kept change with the peak learning rate, at each width?** At width 64 the formula says a higher peak keeps more there; the runs show the
   opposite (NEXT-STEPS.md, schedule picker). Published claim to check: rule 4 (a higher peak costs less than its
   size, least in small models).

## 2. Final-loss (medium)

**Predict:** the final validation loss from the training settings. 1,163 frozen runs, widths 24 to 1024, 512 to
16,384 steps. [problems/final-loss](../problems/final-loss/).

**Current best:** lr_area, 12 constants, score 1 0.0839 (★). **Floor:** 0.0019. The best formula is about 44
times the floor away.

**Why promising:** the gap to the floor is the widest in the repo, and two published schedule laws are not
on the leaderboard yet. It is medium, not strong: there is no paper on these runs yet, and the closest
published laws (Chinchilla, the annealing law, the multi-power law) already cover the main terms, so a new
term has to beat them.

**Open questions** (map numbers from `tools/knob_map.py final-loss <knob> --formula
problems/final-loss/formulas/lr_area.py`, 2026-11-27):

1. **How does the final loss change with width at the largest widths?** The largest errors are at widths 768 and 1024 (problem README).
2. **How does the final loss change with the minimum learning rate?** min_lr_frac slice 0.1269 for lr_area, its
   worst slice. Map: against min_lr_frac 0, the 193 matched pairs at 0.1 end 0.0079 lower; lr_area predicts
   0.0097 higher and gets the sign right in 87 of 193.
3. **How does the final loss change with the number of heads, and with sequence length?** Slices 0.1100 and 0.1106 for lr_area; no formula has a term for either.
4. **Which published schedule laws do these runs confirm or contradict?** The annealing law (Tissue et al. 2024, arXiv:2408.11029) and the
   multi-power law (Luo et al. 2025, arXiv:2503.12811) are not on this leaderboard (both are on loss-curve, and
   CLAIMS.md C31 reports the annealing law below Chinchilla on these runs). Adding one as a published
   baseline, with where it fits and where it breaks, is a result; beating it is a new formula.

## 3. Forgetting-curve (medium)

**Predict:** the share of fact knowledge kept at each of 8 readings after the facts, from the settings. 1,283
frozen runs (10,264 rows), widths 24 to 2048. [problems/forgetting-curve](../problems/forgetting-curve/).

**Current best:** clock_zb, 12 constants, score 1 0.0612 (★). **Floor:** 0.0043, 14 times below the best.

**Why medium:** one score run takes about 24 s and novelty_check over 3 minutes, so a few-hours run fits about
20 candidates. Open question: how does the share kept change during the run, step by step (question 4 of
forgetting above)? CLAIMS.md C10 already reports facts fading as a power of the learning-rate sum.

## Not ready yet

Do not pick these for a paper run, even if the user asks: say what is missing and offer forgetting or
final-loss instead.

| Problem | What it lacks |
|---|---|
| Speedrun lm-tiny ([speedrun/](../speedrun/)) | It is a training competition, not formula discovery: every entry needs training runs (about 5 minutes each on an M4 MacBook), and there are no frozen runs to fit a formula on. Fits the 3-day version. |
| Speedrun world-model-tiny, rl-tiny ([speedrun/](../speedrun/)) | Training competitions like lm-tiny: every entry needs training runs, and there are no frozen runs to fit a formula on. |
| Post-training | No problem folder, no frozen runs and no scorer in the repo yet. |
| The 60 topics in IDEAS.md | No problem folder: they need frozen runs, a target and a scorer first. |
