# lm-tiny record review, 2026-12-01

Fairness review of the 3 record folders that existed before 2026-12-01 against the rules in [README.md](README.md) and
[speedrun/README.md](../../README.md). No score was changed; changing a score needs a rerun.

## Checks that hold for all 3

- **Scorer and counter unchanged.** `eval.py` and `train.py` (the baseline) have not changed since commit 16255d8,
  which added the baseline record. `common/flops.py` changed once after that (4aee495, 2026-12-01): it moved the
  lm-tiny input setup into `fast_count_inputs`, so the count is the same. Today's fast counts give each record's
  FLOPs exactly: 2.42381e11 x 412 = 9.9861e13, 1.87929e11 x 532 = 9.9978e13, 8.04703e10 x 1242 = 9.9944e13.
- **`check_submission.py`:** the plain check and `--count` pass for each record. `--count` (3 real cpu steps
  against the fast count) gives -0.10%, -0.10% and -0.19%, all under the 1% tolerance. No non-standard ops.
- **Artifact:** each train.py writes the lzma artifact under `--record`, loads the weights back from it and scores
  that model. Sizes 7,896,828, 12,053,604 and 12,211,900 bytes, all under 16,000,000.
- **Evaluation:** `ev.total_nats` is called once on the whole validation stream, under `torch.no_grad`, with no
  optimizer step after training.
- **No validation text in training:** the train.py files read validation data only after training, to score.
  `sp1024.model` is trained on the first 15,000 training documents (`prepare_data.py`). Training text reaches the
  model only through `Batches`, inside the counted steps; the hashed tables learn inside those steps.
- **Minimum gain:** each record beats the record before it by more than 0.005. The paired 2-SE rule does not apply
  yet: lm-tiny has no `eval_items` in `track.json` and no `per_item.json` (speedrun/README.md says it comes later).

## Per record

| record | bpb | verdict |
|---|---|---|
| 2026-11-27_baseline | 1.9319 | fair; train.py equals the track's default train.py |
| 2026-11-28_bigram-ve-3layers | 1.8273 | candidate, not verified; superseded by ngram-tables, so not on the leaderboard |
| 2026-11-28_ngram-tables | 1.7682 | fair by the code and log; trained on cpu (float32), never rerun on mps |

**bigram-ve-3layers.** Committed as a "record candidate" (90434ea, 2026-11-28 00:04 SGT). Its train.py equals
the `search/search.py` that made the run (a70420b), with the run's flags as defaults. It was never added to the
leaderboard because a maintainer rerun is required first, and its `train.log` holds only the result line (the
run's stdout was not kept). That rerun never happened, and ngram-tables (1.7682) beat it by 0.059 before it could go on the board, so it
stays off. Its README and the track README now say this. One harmless bug: `args.device or "cuda" if ... else ...`
ignores `--device` when there is no cuda; the record run used mps, the default anyway.

**ngram-tables.** The settings are module defaults that env vars can override; the log was made with them passed as
env vars, and today's `--count` with the defaults gives the logged step count. The `--record` loop lowers the
table bits until the artifact fits (4 bits: 16,624,532 bytes; 3 bits: 12,211,900); it uses only the file size. The
run was on 4 cpu cores in float32. On mps the same script trains in bf16, so an mps rerun may differ slightly.

## Runs as committed

`check_submission.py --count` imports each record's train.py from its folder, builds the model and runs 3 real
training steps: all 3 work as committed. A short run of each script's whole `main()` (data, training, scoring),
`python3 records/<record>/train.py --budget 1e12 --val-docs 100` on mps (M4), also works for all 3:

| record | steps | val_bpb (100 docs, 1e12) | train s |
|---|---|---|---|
| baseline | 4 | 3.1250 | 1.5 |
| bigram-ve-3layers | 5 | 2.9918 | 1.5 |
| ngram-tables | 12 | 2.7367 | 2.6 |

bigram-ve-3layers ran at 0.3 s per step here, so its logged 4.1 s per step most likely came from other jobs on the
Mac during that run, not from the code.

## sp4096-one-layer (PR #48), rerun 2026-12-01

Rerun on mps (M4): `python3 search/make_vocab.py --vocab 4096`, then
`nice -n 10 python3 records/2026-12-01_sp4096-one-layer/train.py --record`.

| | submitted | rerun |
|---|---|---|
| val_bpb | 1.5946 | 1.5947 |
| steps | 817 | 817 |
| full count vs fast count | +0.23% | +0.23% |
| artifact bytes | 15,471,768 | 15,431,344 |
| train s | 337.4 | 371.4 |

- `check_submission.py --artifact` on the rerun's file: val_bpb 1.5947, 0 problems. `--count`: -0.27%.
- The sp4096 tokenizer is trained on the first 20,000 training docs only (`search/make_vocab.py`), and
  `eval.check_lossless` passes on the validation stream. The tokenizer file is inside the artifact.
- The `.model` hash differs from the README's because the file stores the local build path
  (`trainer_spec.model_prefix`); pieces, scores and token files are identical.
- Max RSS 1.30 GB. Gain over ngram-tables: 0.174. Merged as dfb253b.

## muon-momentum-0.6 and muon-sinkhorn-norm (plain transformer), review 2026-12-05

Both are on the plain-transformer board. Both were made with `--record` on the maintainer's MacBook M4 (mps), so
the record run is the maintainer run.

| | muon-momentum-0.6 | muon-sinkhorn-norm |
|---|---|---|
| val_bpb (all 1,000 docs, from the artifact) | 1.8834 | 1.8746 |
| gain over the board's previous best | 0.0485 (baseline) | 0.0088 (muon-momentum-0.6) |
| full count vs fast count | +0.20% | +0.20% |
| non-standard ops | none | none |
| artifact bytes | 7,898,416 | 7,892,248 |
| train s (cap 600) | 141.5 | 150.4 |

- **Code:** `diff` against the baseline `train.py` shows only optimizer changes: Muon lr 0.05 to 0.1, momentum 0.95
  to 0.6 (then 0.5), the micro-batch split 32 to 8 (same math, less memory), freeing the optimizer state before
  evaluation, and (sinkhorn) 5 lines in `Muon.step` that rescale rows and columns of the update. Data loading,
  model, scoring call and artifact code are the baseline's. No lookup tables, sp1024 tokenizer.
- **Validation use:** the settings were picked from screens on the first 200 of the 1,000 scored validation
  documents (all runs in [experiments/optimizer/runs.tsv](experiments/optimizer/runs.tsv)). That tunes the
  settings slightly to the score. Size of the effect: the best of 130 runs that differ only by noise
  (0.0005 bpb) beats the mean by about 3 noise units, 0.0016 bpb, under a fifth of the 0.0088 gain. The track
  README's research tips now say this, so every contributor screens the same way.
- **Verdict:** fair by the rules. Both scores come from one run each; the run-to-run noise (0.0005) is far below
  both gains.
