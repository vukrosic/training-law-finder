# Optimizer experiments (plain transformer)

- `runs.tsv`: every run, one line each: label, FLOP budget, validation docs (200 = screen, 1000 = all), steps, bpb,
  train seconds, and the env knobs that were set (the rest are defaults). About 75 bytes per run.
- `optim.py`: the baseline train.py with all knobs; rerun any row with its knobs.
- `run.sh`: runs one setting and appends its line to `runs.tsv`.

The ideas and verdicts are summarized in [../../TRIED.md](../../TRIED.md). Add your runs here in the same pull request.
MICRO (micro-batch split) is not listed: it changes memory, not the math.
