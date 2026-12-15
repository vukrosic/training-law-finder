# Track lm-tiny

Train the best small language model you can with 1e14 training FLOPs, a 16 MB model file and no more training time
than the baseline on a MacBook M4 (162.4 s, cap 163 s). Score: validation bits per byte (bpb) on FineWeb-Edu,
lower is better.

## Leaderboard

| bpb | record | who | what changed | date | train time (M4) |
|---|---|---|---|---|---|
| 1.8746 | [muon-sinkhorn-norm](records/2026-12-05_muon-sinkhorn-norm/) | vukrosic | Muon update with rows and columns normalized (3 Sinkhorn rounds), momentum 0.5 | 2026-12-05 | 150 s (rerun pending) |
| 1.8834 | [muon-momentum-0.6](records/2026-12-04_muon-momentum-0.6/) | vukrosic | Muon lr 0.1 and momentum 0.6 (was 0.05, 0.95) | 2026-12-04 | 142 s |
| 1.9319 | [baseline](records/2026-11-27_baseline/) | vukrosic | 4 layers, width 192, Muon + Adam, sp1024 tokenizer | 2026-11-27 | 162 s |

Every run trains with the same 1e14 FLOPs, so the bpb comparison is fair. Train time is measured on the MacBook
M4 and only has to stay at 163 s or less; it does not change the ranking.

- **Rerun pending:** muon-sinkhorn-norm gets one rerun on an idle Mac. If it trains longer than 163 s, it comes
  off the board and muon-momentum-0.6 is the record ([TRIED.md](TRIED.md), "Open leads").
- **Earlier records** that train longer than 163 s keep their folders but are off the board:
  [sp4096-one-layer](records/2026-12-01_sp4096-one-layer/) 1.5946 (337 s),
  [ngram-tables](records/2026-11-28_ngram-tables/) 1.7682 (1,972 s on cpu),
  [bigram-ve-3layers](records/2026-11-28_bigram-ve-3layers/) 1.8273 (2,197 s, never rerun).
- Review of all records: [REVIEW.md](REVIEW.md).

### Unranked candidate awaiting an M4 rerun

| CPU bpb | candidate | who | change | date | train time (M4) |
|---|---|---|---|---|---|
| 1.8607 | [rmsnorm-lr-0025](records/2026-12-13_rmsnorm-lr-0025/) | rea121169-web | RMSNorm gain LR 0.04 to 0.0025 | 2026-12-13 | pending |

## Start here

```bash
cd speedrun/tracks/lm-tiny
pip install torch numpy sentencepiece huggingface_hub
python3 prepare_data.py                          # 150 MB from Hugging Face, checks sha256
python3 train.py --budget 1e12 --val-docs 100    # quick check, about 10 s
```

1. Read [TRIED.md](TRIED.md) so you don't repeat an idea.
2. Copy the record folder to `records/<date>_<your-idea>/` and change one thing in its `train.py`.
3. Test it small, `train.py --budget 3e13 --val-docs 200` (about 45 s on an M4), and compare with the unchanged
   record script under the same flags.
4. Run it in full with `--record` (about 2.5 minutes of training plus 30 s of evaluation). If it beats the best by
   0.005 bpb or more, [submit](#submit) it. You don't need a Mac: the maintainer reruns every record on the M4.

## Rules

1. **Budget:** at most 1e14 training FLOPs, counted by [common/flops.py](../../common/flops.py) (counter
   `all-ops-v1`). Every op counts, not only matrix multiplies:

   | op | FLOPs |
   |---|---|
   | matrix multiply, attention, convolution | 2 per multiply-add |
   | FFT | 5 n log2(m), n elements, transform length m |
   | sort, topk, median | n log2(m), m = length of the sorted dim |
   | eigh, svd, qr, solve, inverse, cholesky | m x n x min(m, n) per matrix |
   | views (view, transpose, slice) | 0 |
   | gathers (embedding, index, gather) | 1 per element read |
   | scatters (index_put, scatter_add) | 1 per element written |
   | every other op (elementwise, softmax, norms, casts, optimizer updates) | 1 per element of its largest input or output |

   `train.py` counts one step before training and runs budget / step FLOPs steps. `--record` counts every step
   on the real device; if that differs from the fast count by more than 1%, the full count is the score.
2. **Time cap:** training (`train_seconds`, without tokenizer build and evaluation) takes at most 163 s in the
   maintainer's `--record` rerun on an idle MacBook M4. Only the rerun decides; leave a margin, since reruns
   have come out 10% slower.
3. **16 MB:** code, tokenizer and weights go into one compressed file (`--record` writes `out/model.xz`), at most
   16,000,000 bytes, and the score is for the model loaded back from it.
4. **Score:** `eval.py` gives bits per byte over the 1,000 validation documents. Use `eval.py` and
   `common/flops.py` unchanged.
5. **New record:** beats the best by at least 0.005 bpb, confirmed by the maintainer's rerun.
6. **Tokenizer:** any, trained only on training text, and it must give back the exact validation text
   (`eval.check_lossless`).
7. **Fair play:** training text reaches the model only through counted PyTorch steps; no learning during
   evaluation; no pretrained weights or outside data; no `torch.compile` or custom kernels in a step.
   Model, optimizer, sequence length, batch size and precision are free.

## Submit

Open a pull request that adds `records/<date>_<name>/` with `README.md` (what you changed), `submission.json`,
`train.log` (under 50 KB) and `train.py` (runs as `python3 records/<date>_<name>/train.py`), and add your row to
the leaderboard. Before it, run:

```bash
python3 ../../common/check_submission.py --count records/<date>_<name>
python3 ../../common/check_submission.py --artifact out/model.xz records/<date>_<name>
python3 ../../../tools/check.py
```

## Tips

- Screen with `--val-docs 200` (the first 200 documents, a few seconds instead of 33 s to score), then confirm the
  winner on all 1,000. Run-to-run noise is 0.0005 bpb.
- Screen at the full 1e14 budget when a change depends on the number of steps (lr, batch size).
- Log every idea in [TRIED.md](TRIED.md); optimizer runs go in [experiments/optimizer/runs.tsv](experiments/optimizer/runs.tsv).

Data: [vukrosic/training-law-speedrun](https://huggingface.co/datasets/vukrosic/training-law-speedrun) (FineWeb-Edu,
30,491 training and 1,000 validation documents, sp1024 tokens). Rules in machine form: `track.json`.
