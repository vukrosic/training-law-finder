"""TinyStories copy for the final-loss transfer test (2026-11-27), built like fast/prep_vocab.py.
Source: roneneldan/TinyStories, TinyStoriesV2-GPT4-train.txt bytes 0-67,108,863 (last partial story dropped) and
TinyStoriesV2-GPT4-valid.txt. Own 1024-token byte-level BPE trained on train stories 0-19,999.
val = first 512 valid stories; train = all whole train stories. id 0 = <|endoftext|> before each story.
usage: python3 -I prep_ts.py"""
import os, json, numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "arena", "data", "tinystories_v1024")
def stories(p):
    s = [x.strip() for x in open(p, encoding="utf-8", errors="ignore").read().split("<|endoftext|>")]
    return [x for x in s if x]
tr_all = stories(os.path.join(H, "dl", "train64.txt"))[:-1]   # last one is cut by the byte range
va = stories(os.path.join(H, "dl", "valid.txt"))[:512]
tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
t = trainers.BpeTrainer(vocab_size=1024, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
tok.train_from_iterator(tr_all[:20000], trainer=t)
tok.save(os.path.join(OUT, "tokenizer.json")); assert tok.token_to_id("<|endoftext|>") == 0 and tok.get_vocab_size() == 1024
meta = {}
for name, docs in [("val", va), ("train", tr_all)]:
    arr = np.concatenate([np.array([0] + e.ids, dtype=np.uint16) for i in range(0, len(docs), 2000) for e in tok.encode_batch(docs[i:i + 2000])])
    arr.tofile(os.path.join(OUT, f"{name}.bin")); nb = sum(len(d.encode("utf-8")) for d in docs)
    meta[name] = {"tokens": len(arr), "utf8_bytes": nb, "bytes_per_token": nb / len(arr), "docs": len(docs)}
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1); print(meta)
