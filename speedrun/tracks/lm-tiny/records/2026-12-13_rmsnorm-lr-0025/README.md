# RMSNorm gain LR 0.0025

This candidate changes one constant in [muon-sinkhorn-norm](../2026-12-05_muon-sinkhorn-norm/train.py).
Adam's base learning rate for all 2,240 RMSNorm gains drops from 0.04 to 0.0025. The common
cooldown, Muon momentum (0.5), three Sinkhorn rounds, tokenizer and model stay the same.

| Seed 0, all 1,000 validation documents | bpb | CPU training time |
|---|---:|---:|
| Matched control, LR 0.04 | 1.8753 | 807.7 s |
| Candidate, LR 0.0025 | 1.8607 | 775.7 s |

These are local FP32 results on an AMD Ryzen 5 5600X running Windows and PyTorch 2.10.0+cpu
with two compute threads. The 0.0146 bpb improvement is for one selected initialization.
The maintainer's M4 score and training time are unknown. The checker flags the CPU time
against the 163 s cap (see [issue #51](https://github.com/vukrosic/training-law-finder/issues/51)).

From `speedrun/tracks/lm-tiny/` with the standard data prepared, run each script with
the same flags. Save each run's `out/model.xz` separately if comparing artifacts.

```sh
python3 records/2026-12-05_muon-sinkhorn-norm/train.py --budget 1e14 --record
python3 records/2026-12-13_rmsnorm-lr-0025/train.py --budget 1e14 --record
```

The candidate used 412 steps, 6,750,208 tokens and 99,792,465,334,916 training FLOPs
by the full counter. Scoring the saved 7,890,408-byte archive again gave 1.8607 bpb.
A four-thread CPU repeat produced a byte-identical archive.
