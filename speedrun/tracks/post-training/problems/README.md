# Draft problems from this track

Two numbers, one folder each, ready to move to `problems/` at the repository root once the data qualifies
(problems/README.md "When a question gets its own folder": 200+ runs, 4+ groups of 5+, a floor, a baseline).

| draft | predict | target column | published law to beat |
|---|---|---|---|
| [rl-gain](rl-gain/) | rise in held-out accuracy after RL post-training | `dacc` | ScaleRL sigmoid in RL compute (arXiv 2510.13786) |
| [rl-forgetting](rl-forgetting/) | rise in FineWeb-Edu loss after RL post-training | `dloss` | Bethune et al. power law in tokens and size (arXiv 2502.06042), SFT form |

Rows come from `train.py --out runs.jsonl`: `python3 problems/to_rows.py runs.jsonl ...` turns every evaluation
point of every run into one row (the learning rate is constant, so the point at step s is an s-step run) and
writes `data/llm.jsonl.gz` in both folders. Step-0 points are left out (their gain and forgetting are 0 by definition).

Groups. Score 1 leaves out one learning rate at a time (`rl_lr`, 5+ rows each), because SmolLM2 has only 3 sizes
and the rules ask for 4 groups. Size extrapolation is score 2: fit on 135M and 360M, commit predictions for 1.7B
to `rounds/` before the 1.7B runs exist.

Floor. "No repeated runs" holds, so the floor comes from pairs the track makes anyway: the same 135M settings run
on CPU (fp32) and on the GPU (bf16). `to_rows.py` prints the RMS of (a - b) / sqrt(2) over such pairs.

Moving a draft: copy the folder to `problems/`, add the columns listed in `to_rows.py` to `core/columns.yaml`, set
FLOOR, then `python3 core/score.py <name> problems/<name>/formulas/mean.py --author <you> --record` and
`python3 core/leaderboard.py <name>`.
