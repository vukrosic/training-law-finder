# Track lm-tiny

Train the best small language model you can with 1e14 training FLOPs, training no longer than the
baseline on a MacBook M4 (162.4 s, cap 163 s). The score is validation bits per byte (bpb) on FineWeb-Edu: lower is better.

## Start here

1. **Set up (about 2 minutes, 150 MB download):** the first four commands under [Run](#run).
2. **Start from the record:** [muon-sinkhorn-norm](records/2026-12-05_muon-sinkhorn-norm/) (1.8746, 150 s of
   training). Any change is allowed within the rules, as long as training takes no longer than the baseline (cap 163 s).
3. **Read [TRIED.md](TRIED.md)** so you don't repeat an idea someone already ran.
4. **Copy the record's folder to `records/<date>_<your-idea>/`, change one thing in its `train.py`, test it small:**
   `python3 records/<date>_<your-idea>/train.py --budget 3e13 --val-docs 200` takes about 45 s on an M4. Run the
   unchanged record script with the same flags and compare.
5. **Run the full record and submit:** the same script with `--record` (about 2.5 minutes of training plus 30 s of
   evaluation; check that the log's `train_seconds` is under 163). If it beats the best by 0.005 bpb or more, open
   a pull request with that folder ([Submit](#submit)). You don't need a Mac: the maintainer reruns every record on
   the MacBook M4 before it goes on the board.

| model | data | metric | constraint | hardware | baseline |
|---|---|---|---|---|---|
| language model | FineWeb-Edu ([vukrosic/training-law-speedrun](https://huggingface.co/datasets/vukrosic/training-law-speedrun)) | validation bits per byte, lower is better | 1e14 training FLOPs and no longer than the baseline's training on a MacBook M4 (mps): 162.4 s, cap 163 s | MacBook (M4, mps), or any machine | 1.9319 bpb |

The name says only the model and its size (see [speedrun/](../../)); the dataset, budget, hardware and metric are the ones above.
The same rules are in `track.json`, which [common/check_submission.py](../../common/check_submission.py) reads. All tracks: [speedrun/](../../).

It is a small nanoGPT-style speedrun that fits on a laptop or one GPU. The budget is FLOPs, so it does not depend
on how fast the machine is or what else runs on it; the 163 s cap (rule 6) stops methods that are cheap in FLOPs
but slow on a real machine. The rules follow
[OpenAI Parameter Golf](https://github.com/openai/parameter-golf): a 16 MB artifact limit as there, and a
FLOP budget in place of 10 minutes on 8xH100.

## Leaderboard

| bpb | FLOPs | train time | date | name | who | what changed |
|---|---|---|---|---|---|---|
| 1.8746 | 9.988e13 | 150 s, mps (rerun pending) | 2026-12-05 | [muon-sinkhorn-norm](records/2026-12-05_muon-sinkhorn-norm/) | vukrosic | Muon update with rows and columns normalized (3 Sinkhorn rounds), momentum 0.5 |
| 1.8834 | 9.987e13 | 142 s, mps | 2026-12-04 | [muon-momentum-0.6](records/2026-12-04_muon-momentum-0.6/) | vukrosic | baseline with Muon lr 0.1 and momentum 0.6 (was 0.05, 0.95) |
| 1.9319 | 9.986e13 | 162 s, mps | 2026-11-27 | [baseline](records/2026-11-27_baseline/) | vukrosic | 4 layers, width 192, Muon + Adam, sp1024 tokenizer |

Review of all records: [REVIEW.md](REVIEW.md).

**Time cap from 2026-12-05: no longer than the baseline (162.4 s, cap 163 s).** The FLOP count charges a table
lookup 1 FLOP per element read, so large hashed tables are nearly free in FLOPs but slow on a real machine:
sp4096-one-layer, with 75.5M of its 76.8M parameters in tables, trains in 337 s, twice the baseline's 162.4 s. The
first cap (600 s, 2026-12-04) still let such records lead. With the baseline's own time as the cap, a record has
to beat the baseline at the same FLOPs and in the same time. The cap changes no score and not the budget, so the
track stays at version 1.

**Risk:** the baseline itself is only 0.6 s under the cap, and a model of the baseline's size and FLOPs may land
over it on a slower rerun. sp4096-one-layer took 337 s in its own run and 371 s in the maintainer's rerun (+10%).
The two records on the board took 150 s and 142 s. A record within a few seconds of 163 s in your own run may
fail the rerun: leave a margin.

**Rerun pending: muon-sinkhorn-norm.** The cap is a flat 163 s of training in the maintainer's rerun on an idle
MacBook M4, not a ratio to the baseline's time. muon-sinkhorn-norm logged 150.4 s, but timed in turns against the
baseline on the same Mac it trains in 1.06-1.12x the baseline's time (the Sinkhorn rounds add many small kernels),
and the Mac ran about 13% faster on 12-04 and 12-05 than on 11-27. It gets one rerun on an idle Mac. If that
rerun trains longer than 163 s, it comes off the board and muon-momentum-0.6 (1.8834) is the record. Details:
[TRIED.md](TRIED.md), "Open leads".

### Earlier records (before the 163 s cap, 2026-12-05)

They keep their scores and folders but are not on the board, because they train for longer than 163 s:

- 1.5946, [sp4096-one-layer](records/2026-12-01_sp4096-one-layer/) (2026-12-01): sp4096 tokenizer, 1 layer of width 96, hashed n-gram tables of 393k rows (40% pruned), seq 512; 337 s on mps (rerun 371 s).
- 1.7682, [ngram-tables](records/2026-11-28_ngram-tables/) (2026-11-28): hashed bigram + trigram tables (131k rows, 3-bit in the artifact), 6 layers of width 128, seq 128; 1,972 s on cpu, not timed on mps.
- 1.8273, [bigram-ve-3layers](records/2026-11-28_bigram-ve-3layers/) (2026-11-28): a candidate that was never rerun; 2,197 s.

## Rules

1. **Budget.** At most 1e14 training FLOPs; the baseline uses them in 162 s on a MacBook (M4, mps). Every op counts, not only
   matrix multiplies. [common/flops.py](../../common/flops.py) (counter `all-ops-v1`) charges each op by its kind:

   | op | FLOPs |
   |---|---|
   | matrix multiply, attention, convolution | 2 per multiply-add |
   | FFT | 5 n log2(m), n elements, transform length m |
   | sort, topk, median | n log2(m), m = length of the sorted dim |
   | eigh, svd, qr, solve, inverse, cholesky | m x n x min(m, n) per matrix |
   | views (view, transpose, slice) | 0 |
   | gathers (embedding, index, gather) | 1 per element read |
   | scatters (index_put, scatter_add) | 1 per element written |
   | every other op (elementwise, softmax, norms, sums, cumsum, casts, optimizer updates) | 1 per element of its largest input or output |

   `train.py` counts one step on the meta device before training (the fast count, under 0.5 s, cached) and runs
   budget / step FLOPs steps. Example: the baseline step is 2.407e11 FLOPs of matrix multiplies and attention
   plus 1.7e9 of everything else. Evaluation is not part of the budget.
2. **Score.** Bits per byte on the fixed validation set, computed by `eval.py`:
   total nats over every predicted validation token / (ln 2 x UTF-8 bytes of the raw validation text).
   Lower is better. Use `eval.py` and `common/flops.py` as they are.
3. **Tokenizer is free.** The default is a 1024-token SentencePiece BPE (`sp1024.model`). A new tokenizer must
   be trained only on the training text and give back the exact validation text (`eval.check_lossless`); show
   that check in your README. The byte count always comes from the raw text, so every tokenizer is scored the
   same way.
4. **Anything else is free:** model size, architecture, optimizer, sequence length, batch size, precision,
   within the fair-play rules below.
5. **New record.** It must beat the current best by at least 0.005 bpb. A maintainer reruns it on the MacBook M4
   before it goes on the board.
6. **Time cap.** Training takes no longer than the baseline (162.4 s, cap 163 s) on a MacBook M4 (mps), measured as `train_seconds` in the
   maintainer's `--record` rerun with nothing else running. Building the tokenizer and evaluation are not part of
   it. Your own runs may use any machine; only the rerun decides. For records dated 2026-12-04 (the first cap) or later,
   [common/check_submission.py](../../common/check_submission.py) fails a `submission.json` whose `train_seconds`
   is over 163. Example it blocks: a method that fits 1e14 FLOPs by moving its work into lookups that the counter
   charges little for but that take 6 minutes to train.

## Fair play

Each rule blocks one shortcut. `common/check_submission.py` checks what it can automatically.

1. **Every op counts.** Example it blocks: mixing tokens with an FFT, which the old matrix-multiply count
   charged 0 FLOPs.
2. **Records are counted on a real device.** `train.py --record` counts every step on the machine that trains;
   if that full count differs from the fast count by more than 1%, the full count is the score. Example it
   blocks: code that checks `x.is_meta` and does less work while the meta count runs.
3. **16 MB.** Code, tokenizer and weights go into one compressed file (`--record` writes `out/model.xz`), at most
   16,000,000 bytes, and the score is for the model loaded back from that file. Example it blocks: a 1 GB
   n-gram table that memorizes the training text.
4. **Training text reaches the model only through counted PyTorch steps.** Outside a step, code may only cut
   the fixed stream into batches and move them to the device; training the tokenizer is the one exception.
   Example it blocks: counting bigrams with numpy before training and loading the table into the model.
5. **Evaluation is one forward pass per token, with no learning.** Example it blocks: updating the weights on
   validation text during evaluation (test-time training).
6. **No outside weights or data.** Weights start random or from a simple formula (zeros, identity). Example it
   blocks: starting from a pretrained model or distilling from one.
7. **No torch.compile or custom kernels in a step.** They hide ops from the counter.

You don't need the full counter unless you use FFT, eigendecompositions, sorts, scans, scatters or custom
kernels. For standard models the fast count is exact (the baseline's full count on mps is 0.2% higher, from
bf16 casts). `train.py` prints `standard ops, fast count is exact`, or names the non-standard ops and asks for
`--full-count`.

## Research tips

- **Search small.** The baseline gets only 4 steps at 1e12, so search runs need a smaller model or batch, for
  example width 64 and batch 8 at 6e11 FLOPs: 113 steps, about 10 s of training on an M4.
  `search/search.py` is that setup, with each record idea behind one flag (`--ve`, `--bigram-buckets`, `--batch`,
  `--model`, `--vocab`); `search/run_queue.py` runs the ideas in `search/queue.txt` one after another.
- **Score search runs on part of the validation set:** `--val-docs 100` takes 2 s instead of 33 s. These are the
  first documents of the scored set, so a setting picked from many screens is slightly tuned to the score:
  confirm the final setting with a full run (all 1,000 documents), and keep a gain only if it is well above the
  run-to-run noise (0.0005 bpb for the plain baseline).
- **Log every run so nobody repeats it:** one row per idea in [TRIED.md](TRIED.md); optimizer runs also go in
  [experiments/optimizer/runs.tsv](experiments/optimizer/runs.tsv) (one line per run, `experiments/optimizer/run.sh`
  writes it).
- **Check an idea's cost before training.** The fast count prints FLOPs per step in under a second.
- **Keep step shapes fixed during a search.** Then the fast count is cached and costs 0 s per run; changing only
  learning rates or initialization does not change the cache key.
- **Compress and full-count only finalists:** `python3 train.py --record`.

## Data

| file | what |
|---|---|
| `train_docs.jsonl.gz` | training text: the first 30,491 documents (150 MB) of FineWeb-Edu `sample-10BT` shard 000 |
| `val_docs.jsonl` | validation text: the first 1,000 documents (4.65 MB) of shard 013 |
| `sp1024.model` | default tokenizer, lossless (byte fallback, no text normalization) |
| `train_*.bin`, `val.bin` | default tokens (61.5M train, 1.88M validation), uint16, each document starts with BOS (id 1) |

All of it is on Hugging Face: [vukrosic/training-law-speedrun](https://huggingface.co/datasets/vukrosic/training-law-speedrun),
with a sha256 for each file. Nothing of it is in git.

## Run

```bash
cd speedrun/tracks/lm-tiny
pip install torch numpy sentencepiece huggingface_hub
python3 prepare_data.py          # downloads the data into data/ here and checks sha256
python3 test_bpb.py              # checks the bpb accounting
python3 ../../common/test_flops.py  # checks the FLOP counter
python3 train.py --budget 1e12 --val-docs 100   # quick check, about 10 s, not a record
python3 train.py --record | tee train.log       # record run: cuda, then mps, then cpu
```

The last line of the log is `result {...}` with `val_bpb`, `flops`, the device and the wall time; a `--record`
run adds `full_count` and `artifact_bytes`, and the line before it lists the full count by op. The artifact is
saved in `out/` (not in git). To check a record before you open the pull request:

```bash
python3 ../../common/check_submission.py --count records/<date>_<name>                      # 3 real steps vs the fast count
python3 ../../common/check_submission.py --artifact out/model.xz records/<date>_<name>      # 16 MB and the score from the file
```

## Submit

Open a pull request that adds one folder, `records/<date>_<name>/`, with:

1. `README.md`: what you changed and why, in a few lines.
2. `submission.json`: `name`, `github`, `date`, `version` (1), `val_bpb`, `flops`, `counter` (`all-ops-v1`),
   `artifact_bytes`, `device`, `train_seconds`, `tokenizer`, `params`.
3. `train.log`: the log of `train.py --record`, trimmed to under 50 KB.
4. `train.py`: the exact script. It must run with `python3 records/<date>_<name>/train.py` from this folder.
   If it needs other packages, add `requirements.txt`.

Add your row to the leaderboard above in the same pull request. `python3 tools/check.py` (from the repository root)
must pass; it runs `speedrun/common/check_submission.py` on every record.
