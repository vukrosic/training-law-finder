# Track post-training

Raise a small base model's accuracy on Countdown and arithmetic with reinforcement learning, within a fixed
RL compute budget, without forgetting its pretraining text. Same code and rules at 135M, 360M and 1.7B.

| model | tasks | metric | constraint | forgetting cap | hardware | baseline |
|---|---|---|---|---|---|---|
| SmolLM2 base 135M / 360M / 1.7B | `tasks.py`: Countdown + arithmetic, 4 levels, numpy, made locally | held-out accuracy (320 problems), higher is better | RL FLOPs: 1e14 / 2.7e14 / 1.27e15 | FineWeb-Edu loss may rise at most 0.05 nats | 135M: laptop CPU; 360M, 1.7B: one 16 GB GPU | not run yet |

The budgets give every size the same number of processed tokens (about 124k at 6N FLOPs per token). The rules
are also in `track.json`, which [common/check_submission.py](../../common/check_submission.py) reads.
Published work closest to this track: [LITERATURE.md](LITERATURE.md).

## Leaderboard

| model | acc | dloss | RL FLOPs | date | name | who | what changed |
|---|---|---|---|---|---|---|---|
| 135M | - | - | - | - | baseline | - | not run yet |

Base models before any training (CPU fp32, measured 2026-11-27; `eval.py` measures them again and caches them in `data/`): 135M accuracy 0.128, FineWeb-Edu loss 2.887 nats per token.

## Rules

1. **Budget.** At most the size's `budgets` value of RL FLOPs. `train.py` counts N FLOPs per processed token
   (N = all weights of the base model): sampling 2N, the update 4N, the KL reference 2N when it is used.
   Prompt tokens count each time they are processed. Evaluation does not count. Count any other model call too.
2. **Score.** `eval.py` as it is: greedy answers to the 320 fixed held-out problems (`tasks.eval_set()`,
   2 tasks x 4 levels x 40), first line only, at most 24 new tokens. `acc` = share right.
3. **Forgetting cap.** `dloss` = loss on 64 x 256 tokens of FineWeb-Edu after training minus before. Above 0.05
   the run is not a record. Both numbers are in the result line.
4. **Data.** Train only on `tasks.make_set` problems (never a held-out prompt) or other text you add and
   describe; no held-out problem, answer or FineWeb-Edu evaluation text in training.
5. **Free:** algorithm (GRPO, PPO, filtering, curricula), group size, learning rate, KL weight, adapters or full
   weights, precision, prompts per step.
6. **New record.** It must beat the current record by more than 2 standard errors of the paired difference over
   the 320 problems (`per_item.json` holds one right/wrong per problem), as in "Records" of
   [speedrun/README.md](../../README.md).

## Data and run

```bash
cd speedrun/tracks/post-training
pip install torch transformers numpy huggingface_hub
python3 prepare_data.py                     # FineWeb-Edu text (sha256-checked) + SmolLM2-135M; add 360M 1.7B for those
python3 test_tasks.py                       # generator and reward checks, no model
python3 train.py --model 135M --device cpu --threads 2 --dry      # setup check, about 10 s
python3 train.py --model 135M --device cpu --threads 2 --eval_every 10 --per_item per_item.json | tee train.log
```

On a Mac use `--device cpu`: MPS reserves 1 GB blocks and passes 2 GB, and bf16 on CPU is 4-7x slower than fp32.
Measured on a shared M-series CPU (2 threads): one step of 8 problems x 8 samples takes 25-37 s, one evaluation
20 s, so the 135M baseline (about 37 steps) takes about 20 minutes. With `--steps 0` (the default) the run stops
when one more step would pass the budget; `--steps N` or `--budget X` give a shorter sweep point. The base-model
evaluation is cached in `data/` after the first run. The last log line is `result {...}`.

## Pipeline

**1. Run the baseline.** The commands above. Your `result` line holds acc, dloss, rl_flops and the curve.

**2. Submit a record.** Open a pull request adding `records/<date>_<name>/` with `README.md` (what changed),
`submission.json` (name, github, date, device, version, model, acc, acc0, dloss, rl_flops, params,
train_seconds), `per_item.json` (from `--per_item`), `train.log` (under 50 KB) and `train.py` (runs as
`python3 records/<date>_<name>/train.py` from this folder). Add a leaderboard row. `python3 tools/check.py`
from the repository root must pass. A maintainer reruns it before it goes on the board.

**3. Add runs.** Every run is a data point for the formulas, record or not. Run a sweep with `--out runs.jsonl`
(one knob at a time: `--lr`, `--beta`, `--group`, `--prompts`, `--level`, `--lora_r`, `--budget`; no repeated
runs of one setting, take more points along a knob instead) and send `runs.jsonl` in an issue or pull
request. Bulk run files go to Hugging Face, not git.

**4. Send a formula.** `python3 problems/to_rows.py runs.jsonl` turns runs into rows for two draft problems,
[rl-gain](problems/rl-gain/) (accuracy gain) and [rl-forgetting](problems/rl-forgetting/) (loss rise).
Copy a baseline in `problems/<name>/formulas/`, change `fit` and `predict`, and score it with
`core/score.py` once the draft moves to `problems/` ([problems/README.md](problems/README.md) says when).
A formula counts if it predicts both numbers for held-out learning rates and for a model size it never saw.
