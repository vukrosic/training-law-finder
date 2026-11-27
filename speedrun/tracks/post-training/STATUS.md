Status 2026-11-27: training stopped by Vuk's order; no run is active and no job is in the A4000 queue.
Done: GRPO + LoRA train.py (budget mode, --dry, --per_item), eval.py (acc on 320 held-out problems + FineWeb-Edu loss), track.json (budgets 1e14 / 2.7e14 / 1.27e15 FLOPs, forget cap 0.05 nats), README pipeline, tests passing.
Draft formula problems rl-gain and rl-forgetting are in problems/ with mean, ScaleRL and power baselines; they wait for real runs.
Next step: the 135M baseline on CPU (about 20 min): nice -n 10 python3 train.py --model 135M --device cpu --threads 2 --eval_every 10 --per_item per_item.json --out logs/runs.jsonl --tag baseline
After that: 135M sweeps one knob at a time, then 360M/1.7B jobs from zero-to-icml/search/posttrain/jobs/first.jsonl (gate.py needs the manager's --force).
