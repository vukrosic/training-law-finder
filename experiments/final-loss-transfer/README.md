# Final-loss data transfer test (stopped 2026-11-27)

Question: does the final-loss formula ([lr_area](../../problems/final-loss/formulas/lr_area.py),
score 1 = 0.0839 on 1,163 FineWeb-Edu runs) work only because every run used FineWeb-Edu?

Test: train the same models on TinyStories with its own 1,024-token tokenizer and the same protocol,
then score three versions: (a) the FineWeb fit unchanged, (b) only E, a0 and b0 refitted on
TinyStories, (c) a full refit on TinyStories. Versions (b) and (c) are scored by leaving one width out.

## Status: stopped by Vuk's order after 7 of 50 runs

| version | result on the 7 runs | FineWeb score 1 |
|---|---|---|
| (a) unchanged | RMSE 0.998; it predicts about 1.0 too high on every run | 0.0839 |
| (b) E, a0, b0 refitted | score 1 0.188 (width 32: 0.224, width 64: 0.152); in-sample 0.034 | 0.0839 |
| (c) full refit | not possible: 12 constants, at most 4 rows per training split | 0.0839 |

What this shows so far:
- The constants do not carry over unchanged. TinyStories is easier text (loss 2.54-3.17 on
  these 7 runs; FineWeb runs have a median of 3.52), so the floor and the size and data terms must be refitted.
- The 7 runs cover only widths 32 and 64 with cosine schedules, so (b) and (c) say almost nothing yet.
- Each run evaluates on 64 sequences of 64 tokens (4,096 tokens). That is noisy: expect about 0.02 in loss.

## What is left

- 43 runs of the grid in `make_jobs.py`: widths 32-512, 512-4,096 steps, learning rates
  0.002-0.032, constant / cosine / WSD schedules, 1-6 layers, batch 32-128, a min-lr variant.
- At about 0.18 s per step on the Mac GPU, that is about 5 hours of runs.
- Then score (a), (b) and (c) with `score_transfer.py`.

## Files

- `prep_ts.py`: builds the TinyStories data: the first 64 MB of TinyStoriesV2-GPT4-train.txt,
  the valid file, and a byte-level BPE with 1,024 tokens trained on 20,000 train stories. Result:
  20.9M train tokens, 128,686 val tokens, 3.16 bytes per token (FineWeb: 2.51).
- `make_jobs.py`: the 50-run grid (writes `jobs_ts.jsonl`, cheapest first).
- `run_ts.py`: the Mac runner. It checks free memory (at least 25%) and swap (at most 5 GB) before
  each run, uses nice 10, caps the MPS memory at about 1.65 GiB and runs one process at a time.
  A crashed run is listed in `killed.txt` and is not rerun unchanged. Peak memory per run was
  370-430 MB.
- `score_transfer.py`: scores versions (a), (b) and (c) on a train.py output file.
- The data: `data/llm/contrib/vukrosic-2026-11-27-tinystories.jsonl.gz` (7 rows, train.py
  output lines without the `facts_eval` field, which this test does not use; it was 98% of the file).
- The scripts expect, next to them, `arena/env/` (a copy of the testbed's `env/` with
  `DATASETS["tinystories_v1024"]` pointing at `arena/data/tinystories_v1024`), `arena/data/ext` and
  the TinyStories files in `dl/`. These are kept out of git.

## Side result: the formula on FineWeb (not recorded on the leaderboard)

`formula_variants.py` is lr_area with optional extra terms, chosen by the environment variables
FL (terms to add) and DROP (lr_area constants to fix at 0).

| formula | constants | score 1 |
|---|---|---|
| lr_area | 12 | 0.0839 |
| lr_area, drop h and g, add cB2·(ln B − ln 64)² | 11 | 0.0805 |
| lr_area, drop h and g, add cB2 and qL·ln(layers/3) in the size term | 12 | 0.0742 |
| the same plus cBD·(ln B − ln 64)²·(ln D − 15) | 13 | 0.0710 |

The 13-constant formula beats the 12-constant one by only 0.0032 (the rule asks for 0.005), so the
12-constant one at 0.0742 is the candidate. Command:
`FL=cB2,qL DROP=h,g` and score `formula_variants.py` with core/score.py.

Rule ablation of lr_area (one rule removed, the rest refitted), as written in the problem README:
peak instead of average learning rate 0.0938, no h 0.0899, no aD 0.0908, no width shift k 0.1114,
no bowl steepening g 0.0829.
