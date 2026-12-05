# Direction tree: how models train

A map of questions an agent can work on, from the widest ("how do models train?") down to one relation
between a target and a knob. Each question has a file in [literature/](literature/) that lists what is
already published, and whether our runs confirm it, contradict it or have not tested it.

**These are starting points.** Each question is "how does target T relate to knob K?", not "find the best
X". When the data shows a clearer relation than the one you started with (another knob, another target, a
different shape), follow it, and say in your notes which question you left and why. Nothing here promises
a paper: a preprint is written only when an agent finds something real that passes the gates in
[agents/novelty.md](agents/novelty.md).

**Before any search:** read [CLAIMS.md](CLAIMS.md), then the literature file of your question from top to bottom. Every claim in it
with the status "confirmed by our runs" is known, and finding it again is not new. A claim marked
"untested" is a fair first task: test it on our runs and record the score. The last section of each file
names the 2-3 published results that new work on the question has to be compared with.

## The tree

```text
how models train
├── LLM pretraining
│   ├── memory of facts
│   │   ├── 1. forgetting vs learning rate, during and after the fact window     strong
│   │   ├── 2. forgetting curve over time vs width and learning rate             medium
│   │   └── 3. recall vs repeats, width and depth                                medium
│   ├── loss
│   │   └── 4. final loss vs schedule shape and learning-rate sum                medium
│   ├── optimizer
│   │   └── 5. best learning rate vs width and depth under Muon                  not ready
│   └── mixture of experts
│       └── 6. load balance vs the router's settings                             not ready
├── post-training
│   ├── 7. pretraining skill lost vs fine-tuning learning rate and steps         not ready
│   └── 8. task accuracy gained vs adapter rank and number of examples           not ready
├── world models
│   ├── 9. rollout error vs horizon and model width                              not ready
│   └── 10. next-frame loss vs model size and frames seen                        not ready
└── RL
    ├── 11. final reward vs learning rate and batch size                         not ready
    └── 12. reward curve over time vs network width                              not ready
```

**strong** = a problem folder with frozen runs, a noise floor, a scoring command and a published formula
to beat. **medium** = the runs exist, but the folder is missing or not merged, or the published formulas
already cover most of the relation. **not ready** = too few runs to score a formula, or none. Training is
stopped, so a "not ready" question can only be read, not extended, until runs are added. Statuses below
were updated on 2026-12-01; the "where the data points" lines are first looks from 2026-11-27, and the ones
that hold up are in [CLAIMS.md](CLAIMS.md) with their claim id.

Run counts are from the run tables on 2026-11-27 (`runs.jsonl.gz`, 24,725 rows; `other_searches.jsonl.gz`,
15,586 rows; see [DATA.md](DATA.md)).

## LLM pretraining

### 1. How does forgetting relate to the learning rate, during and after the fact window?

- **Target:** share of planted facts still known at the end of training. **Knobs:** the learning rate
  while the facts are shown, the sum of the learning rate after them (S), weight decay, minimum learning
  rate, peak.
- **Status: strong.** 375 frozen runs, widths 64 to 1024, floor 0.0126, best formula end_z2_wd, 0.0411.
  Problem folder: [problems/forgetting](problems/forgetting/). 1,484 runs of the same clean protocol are
  in the run table.
- **Literature:** [literature/forgetting-vs-learning-rate.md](literature/forgetting-vs-learning-rate.md)
- **Where the data points today:** S after the window sets most of the forgetting. The learning rate
  during the window is not a column yet, weight decay held out costs 12.1 points, window position 8.5
  (CLAIMS.md C06, C10).
  Open tasks: [agents/directions.md](agents/directions.md), section 1.

### 2. How does the forgetting curve over time relate to width and learning rate?

- **Target:** share of fact knowledge kept at every reading after the window, not only at the end.
  **Knobs:** steps or learning-rate sum since the facts, width, peak learning rate.
- **Status: strong.** 8,121 runs in the run table hold the whole curve; 1,445 of them are the clean
  protocol with 8 readings each. Problem folder: [problems/forgetting-curve](problems/forgetting-curve/),
  1,283 frozen runs (10,264 rows), floor 0.0043, best formula clock_zb, 0.0612.
- **Literature:** [literature/forgetting-curve-over-time.md](literature/forgetting-curve-over-time.md)
- **Where the data points today:** constants fitted on end points miss the readings inside the run by
  8.0 points, most where 30% to 70% of the facts are kept
  ([NEXT-STEPS.md](drafts/forgetting-rules/NEXT-STEPS.md), check 4). Facts fade as a power of the
  learning-rate sum (CLAIMS.md C10).

### 3. How does recall relate to repeats, width and depth?

- **Target:** bits of a fact the model stores (`bits_by_k`), per number of times the fact was shown.
  **Knobs:** repeats k (1 to 128), width, layers, steps.
- **Status: medium.** Every one of the 24,725 runs has the end-of-run probe; 9,312 show facts 1 to 128
  times, 14,242 show each fact once. No problem folder and no floor on main yet. Width and depth are
  tangled in the clean runs: the wide models are the deep ones.
- **Literature:** [literature/recall-vs-repeats-width-depth.md](literature/recall-vs-repeats-width-depth.md)
- **Where the data points today:** recall is log-linear in repeats and in model size, as published. One
  doubling of the repeats removes 0.61 bits, one doubling of the size 1.46 bits; held-out error 4.84 bits
  (CLAIMS.md C28).

### 4. How does the final loss relate to the schedule shape and the learning-rate sum?

- **Target:** final validation loss. **Knobs:** schedule (constant, cosine, warmup-stable-decay), peak,
  minimum learning rate, the sum or mean of the learning rate, steps, width.
- **Status: medium.** 1,163 frozen runs, widths 24 to 1024, floor 0.0019, best formula 0.0633 (kaplan_batch_depth by omarfathy7, 10 constants, 33 times
  the floor; before it lr_area 0.0839). Problem folder: [problems/final-loss](problems/final-loss/). 14,242 more runs from a
  schedule search are in the run table. It is medium because published schedule formulas already cover
  the main terms. One of them is now scored on our runs (the annealing law, 0.1811, worse than
  Chinchilla, CLAIMS.md C31); the multi-power law is scored on [problems/loss-curve](problems/loss-curve/).
- **Literature:** [literature/final-loss-vs-schedule.md](literature/final-loss-vs-schedule.md)
- **Where the data points today:** at the same peak, flat with a linear decay over the last 20% has a
  lower loss than cosine in 105 of 109 pairs of runs, and cosine to 10% of the peak beats cosine to zero
  in 91 of 153 (CLAIMS.md C25).

### 5. How does the best learning rate relate to width and depth under Muon? Does it move at all?

- **Target:** the peak learning rate with the lowest loss in a sweep (one number per sweep, not per run).
  **Knobs:** width, layers.
- **Status: not ready.** 131 sweeps with 4 or more learning rates exist, 97 of them with the best value
  inside the grid, but they cover only 11 pairs of width and depth (widths 32 to 384), and the grids were
  centered differently per width. 120 more runs compare Muon and Adam at five sizes (`muscale`). A
  problem folder needs 200 measured values; this has 97. The yes-or-no question (does it move?) can be
  read from these sweeps; a formula cannot be scored.
- **Literature:** [literature/best-learning-rate-vs-width-depth-muon.md](literature/best-learning-rate-vs-width-depth-muon.md)
- **Where the data points today:** it moves. The best peak falls about as width^−0.64 in the sweeps and
  width^−0.67 in the final-loss fit; depth shows no clear effect. No paper found states this number for
  Muon (CLAIMS.md C26).

### 6. How does mixture-of-experts load balance relate to the router's settings?

- **Target:** how unevenly tokens spread over experts (`load_cv`, `maxvio`, share of unused experts).
  **Knobs:** number of experts, experts per token, balancing method and its rate, width, learning rate.
- **Status: not ready.** 13,039 mixture-of-experts runs record the load numbers, but 7,990 are 150 steps
  long (332 have 1,000 steps or more), there is no floor, and no problem folder. The router's own
  settings barely vary: 13,035 runs route each token to 3 experts, and 12,981 use the same balancing
  method (a bias update with no extra loss term, rate 0.001). What does vary: 16 or 64 experts, 53 to
  2,400 steps, the learning rate and the width (64 to 160). So today the data can only relate load
  balance to run length, number of experts and learning rate.
- **Where the data points today:** load_cv falls with run length (0.95 at 150 steps, 0.51 at 600, 0.38
  at 2,400), is about twice as high with 64 experts as with 16 (1.55 against 0.82 at 150 steps), and
  rises with the learning rate in 8 of 9 groups of runs. Means over runs of other searches, not a
  controlled comparison.
- **Literature:** [literature/moe-load-balance-vs-settings.md](literature/moe-load-balance-vs-settings.md)

## Post-training

No frozen runs. The speedrun track [post-training](speedrun/tracks/post-training/) (open pull request
`post-training-v2`) has tasks, an evaluation and a training script, with task tests only; no run has been
made. Literature is not searched yet for these two.

- **7. How does the pretraining skill lost relate to the fine-tuning learning rate and steps?**
  Not ready: 0 runs. It is the fine-tuning twin of question 1, so read that literature file first.
- **8. How does the task accuracy gained relate to adapter rank and number of examples?** Not ready: 0 runs.

## World models

No frozen runs. The speedrun track [world-model-tiny](speedrun/tracks/world-model-tiny/) is a training
competition (best 20.0 on its rollout score); its runs are not collected as a run table. Literature is not
searched yet.

- **9. How does rollout error relate to horizon and model width?** Not ready: 0 runs.
- **10. How does next-frame loss relate to model size and frames seen?** Not ready: 0 runs.

## RL

No frozen runs. The speedrun track [rl-tiny](speedrun/tracks/rl-tiny/) (Snake, 2e6 environment steps, best
9.1 food) is a training competition; its runs are not collected as a run table. Literature is not searched yet.

- **11. How does final reward relate to learning rate and batch size?** Not ready: 0 runs.
- **12. How does the reward curve over time relate to network width?** Not ready: 0 runs.

## Adding a question

1. Phrase it as "how does T relate to K?" and put it under an area.
2. Count the runs that measure T and give the status by the rule above.
3. Write `literature/<slug>.md` in the format of [literature/README.md](literature/README.md) before
   any formula search: one search of everything, one of the last 12 months.
4. When our runs test a published claim, change its status in the literature file and add the score and
   the command. A finding that holds up goes to [CLAIMS.md](CLAIMS.md).
