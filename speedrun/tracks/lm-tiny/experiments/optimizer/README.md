# Optimizer experiments (plain transformer)

- `runs.tsv`: every run, one line each: label, FLOP budget, validation docs (200 = screen, 1000 = all), steps, bpb,
  train seconds, and the env knobs that were set (the rest are defaults). About 75 bytes per run.
- `optim.py`: the baseline train.py with all knobs; rerun any row with its knobs.
- `run.sh`: runs one setting and appends its line to `runs.tsv`.

Rerun a row: set its knobs as environment variables and give it a label, from `speedrun/tracks/lm-tiny/`:

```bash
OPT=sink SINK=3 LR_MUON=0.1 MUON_MOM=0.5 MICRO=8 sh experiments/optimizer/run.sh my-label 1e14
```

That is the muon-sinkhorn-norm setting on the first 200 validation documents (1.8864, about 2.5 minutes on an M4);
`VD=0` scores all 1,000. Use 3e13 in place of 1e14 for a 45 s screen.

The ideas and verdicts are summarized in [../../TRIED.md](../../TRIED.md). Add your runs here in the same pull request.
MICRO (micro-batch split) is not listed: it changes memory, not the math.
