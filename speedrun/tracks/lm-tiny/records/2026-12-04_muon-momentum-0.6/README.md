# Muon momentum 0.6: 1.8834 bpb (plain transformer)

The baseline model and data with two optimizer numbers changed. No lookup tables, no n-gram features, no new
tokenizer: a plain transformer. Beats the baseline (1.9319) by 0.0485 bpb.

- Model: the baseline. 4 layers, width 192, 3 heads of 64, SwiGLU hidden 512, 2.16M parameters, sp1024 tokenizer.
- Changed: Muon lr 0.05 to 0.1, Muon momentum 0.95 to 0.6 (Nesterov kept). MICRO 32 to 8 (same math, less memory).
- Same as baseline: Adam (betas 0.8, 0.95) on embedding (lr 0.6), head (0.008), norms (0.04); constant lr, then
  linear to 0 over the last 40% of steps; batch 64 x 256 tokens, 412 steps, 6.75M tokens.
- FLOPs: fast count 9.987e13; full count on mps 1.0006e14 (+0.20%, the bf16 casts), under the 1% tolerance.
- Artifact (code + tokenizer + float32 weights, lzma): 7,898,416 bytes of the 16,000,000 allowed.

Run from `speedrun/tracks/lm-tiny/`: `python3 records/2026-12-04_muon-momentum-0.6/train.py --record`.
Training took 141.5 s on a MacBook Pro M4 (mps); evaluation 11.5 s.

## Why momentum 0.6

At 412 steps, momentum 0.95 averages over about 20 steps of old gradients, 5% of the whole run. Lower momentum
follows the current gradient. Screens at 3e13 FLOPs (123 steps, first 200 validation documents), Muon lr 0.1:

| Muon momentum | 0.95 | 0.9 | 0.85 | 0.8 | 0.7 | 0.6 | 0.5 | 0.4 |
|---|---|---|---|---|---|---|---|---|
| bpb | 2.1722 | 2.1512 | 2.1394 | 2.1316 | 2.1254 | **2.1230** | 2.1299 | 2.1305 |

Learning rate at momentum 0.95: 0.05 2.2089, 0.1 2.1722, 0.15 2.1806.

Full runs at 1e14 FLOPs (all 1,000 validation documents, float model before packing):

| run | bpb |
|---|---|
| lr 0.1, momentum 0.8 | 1.8944 |
| lr 0.1, momentum 0.8, NorMuon (per-row second moment) | 1.8911 |
| lr 0.1, momentum 0.6 | **1.8822** |
| lr 0.15, momentum 0.6 | 1.8896 |
| lr 0.1, momentum 0.6, batch 32 (824 steps) | 1.8914 |

## Tried, no gain over this setting (screens, 3e13 FLOPs)

- NorMuon at momentum 0.6: 2.1195 vs 2.1230 in the screen, not confirmed at full budget.
- Polar Express Newton-Schulz coefficients: 2.1220.
- Adam beta1 0.7: 2.1211. Embedding lr 1.0: 2.1401.
- AdaMuon (elementwise second moment after Newton-Schulz): best 2.1678 at lr 0.03.
- MARS-style gradient correction on Muon: worse at momentum 0.6 (2.1290 to 2.1539).
- Worse: no Nesterov (+0.03), cautious masking (+0.06), Muon on the head (+0.05), Adam on block matrices
  (+0.11), weight decay 0.1 (+0.008), head lr 0.016 (+0.02).
