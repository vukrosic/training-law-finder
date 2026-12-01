# One layer, 4,096-token vocabulary, bigger tables: 1.5946 bpb

0.174 bpb below the previous record (1.7682), at 9.998e13 of the 1e14 FLOPs (counter all-ops-v1).

With hashed n-gram tables doing most of the work, depth stops paying for itself: each layer costs FLOPs that
buy more tokens instead. This record keeps the tables, drops to one transformer layer and spends the budget on
2.6x more tokens of a larger vocabulary.

- **4,096-token tokenizer.** SentencePiece BPE with the same settings as the default sp1024 (byte fallback, no
  normalization), trained on training text only by `search/make_vocab.py`. 3.44 bytes per validation token
  against 2.47 for sp1024, so each FLOP covers more text, and the n-gram tables see longer contexts.
- **One layer of width 96**, 3 heads of 32, SwiGLU hidden 256, value embedding in the layer (as in modded-nanogpt).
- **Tables of 393,216 rows each** (bigram and trigram, width 96), indexed by Fibonacci hashing of the token ids.
  Table lr 0.1.
- **Training:** sequence length 512, batch 64 (32,768 tokens per step), micro-batches of 8, 817 steps,
  26.8M tokens. Muon lr 0.05 momentum 0.8, embedding lr 0.3, head lr 0.008, cooldown over the last 60%.
- **76.8M parameters**: 75.5M in the two tables, 0.39M each in the token embedding, value embedding and head,
  0.11M in the attention and MLP weights.
- **Artifact (15,471,768 bytes).** Table rows are ranked by norm: the lowest 40% are dropped (stored as zeros),
  the next 30% are ternary (one scale per row), the rest 3-bit levels with one float16 scale per row. Other
  matrices are 8-bit per row. Packing costs 0.005 bpb (1.5895 before, 1.5946 after). `--record` prunes 5% more
  table rows at a time if the file is over 16 MB; here it fit on the first try.

Full count (`--record`, every step on mps): 1.002e14, 0.23% above the fast count. `check_submission.py --count`:
-0.27% on cpu. Training took 337 s on a MacBook M4 (mps, bf16 autocast).

## Tokenizer

Build it before running `train.py` (a few minutes of cpu; the files stay out of git):

    python3 search/make_vocab.py --vocab 4096    # writes data/sp4096/

The build is deterministic; a second build gave byte-identical files. The artifact holds the
tokenizer. sha256:

| file | sha256 |
|---|---|
| sp4096.model | 7bd0496f5913600501f87ae4d7802855d69b14e2acb8b9b3be175dff369d45a6 |
| val.bin | 86b339da3a9dacf38e6552866105c1980a715ab252f39cee4b1cbc8568c64a35 |
| train_000.bin | 1a63c04276250bc787479c66f14b38484ae7ad7aa9ef896e7c1de631c5dfdc00 |

Lossless check on the validation text: `eval.check_lossless` returns True; 1,353,604 tokens decode back to the
exact 1,000 validation documents. The bpb divides by the raw validation bytes (4,654,540), as for every tokenizer.

`train.py` reads `data/sp4096/` (`TOK_DIR`). `check_submission.py --artifact` now scores a record's `TOK_DIR` when
it defines one, and `GPT.load_state_dict` unpacks the stored levels, so the checker loads the artifact as is.

## How it was found

All runs at 1e14 on the whole validation set, on mps, float weights unless marked.

| step | bpb |
|---|---|
| previous record settings, on mps | 1.7674 |
| sp2048 / sp4096 / sp8192 (6 layers, width 128) | 1.7327 / 1.7086 / 1.7058 |
| sp8192, 16,384 tokens per step: 8 / 6 / 4 / 3 / 2 / 1 layers | 1.7026 / 1.6816 / 1.6624 / 1.6499 / 1.6404 / 1.6405 |
| sp4096, 2 layers, width 96 | 1.6142 |
| 1 layer, width 96 | 1.6100 |
| 32,768 tokens per step | 1.6075 |
| tables 393,216 rows | 1.6025 |
| 3 heads | 1.6000 |
| sequence 512 x batch 64 | 1.5895 |
| packed into the artifact (this record) | 1.5946 |

Each layer removed helped down to 2 layers, and 1 layer tied 2; at one layer the head (4,096 x 96) is most of
the per-token cost. Width 96 beat 128 and 64. Sequence 512 gained 0.011 over 128 at the same tokens per step; 256 gave the same.

Did not help: a 4-gram table (+0.009), 2 layers at sequence 512 (+0.015), SwiGLU hidden 384 (+0.005), table
lr 0.2 (+0.004), clipping table scales at the 98th percentile when packing. Within 0.002: SwiGLU hidden 128,
6 heads, table lr 0.06, Muon lr 0.08, a bigram logit bias on the output (screened at 1e13).
