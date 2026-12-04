# Muon with Sinkhorn row and column normalization: 1.8746 bpb (plain transformer)

The previous plain-transformer record (muon-momentum-0.6, 1.8834) with one change to Muon's update and momentum
0.5. No lookup tables, no n-gram features, no new tokenizer. Beats it by 0.0088 bpb and the baseline (1.9319) by
0.0573.

- Change: after Newton-Schulz, each block matrix's update gets 3 rounds of "divide every row by its RMS, then
  every column by its RMS", then is rescaled to its original Frobenius norm. 5 lines, no optimizer state.
- Muon momentum 0.6 to 0.5 (Nesterov kept), lr 0.1. Everything else as muon-momentum-0.6.
- Model: 4 layers, width 192, 3 heads of 64, SwiGLU hidden 512, 2.16M parameters, sp1024 tokenizer.
- FLOPs: fast count 9.988e13; full count on mps 1.0008e14 (+0.20%). The normalization adds 0.006% FLOPs.
- Artifact (code + tokenizer + float32 weights, lzma): 7,892,248 bytes of the 16,000,000 allowed.

Run from `speedrun/tracks/lm-tiny/`: `python3 records/2026-12-05_muon-sinkhorn-norm/train.py --record`.
Training took 150.4 s on a MacBook Pro M4 (mps); evaluation 12.3 s.

## Why

Newton-Schulz makes the update's singular values about equal, but its rows (one per output unit) and columns
(one per input unit) still have different sizes, so some units move more than others each step. NorMuon fixes
rows with a running second moment; at this length (412 steps) its memory does not help: beta2 0 (no memory) is
as good as 0.95. So the averaging is not what matters, the equal row sizes are. Equalizing columns as well
(Sinkhorn) is better again.

Runs at 1e14 FLOPs, Muon lr 0.1, first 200 validation documents (reference: momentum 0.6, plain Muon = 1.8930,
run-to-run noise 0.0005):

| update after Newton-Schulz | momentum | bpb |
|---|---|---|
| none (previous record) | 0.6 | 1.8930 |
| NorMuon, beta2 0.95 / 0.8 / 0.5 / 0 | 0.6 | 1.8897 / 1.8883 / 1.8883 / 1.8882 |
| columns only | 0.6 | 1.8890 |
| Sinkhorn, 1 / 3 / 10 rounds | 0.6 | 1.8885 / 1.8871 / 1.8887 |
| Sinkhorn 3 rounds | 0.4 / **0.5** | 1.8895 / **1.8864** |
| Sinkhorn 3 rounds, lr 0.13 / lr 0.08 at momentum 0.5 | 0.6 / 0.5 | 1.8894 / 1.8886 |

All 1,000 validation documents, float model before packing: Sinkhorn 3 rounds, momentum 0.5 = 1.8744.

The rest of the tried ideas, with results, are in [TRIED.md](../../TRIED.md).
