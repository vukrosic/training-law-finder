"""The only scorer of the post-training track: held-out accuracy and forgetting.

    acc   = share of the fixed held-out problems (tasks.eval_set(): 2 tasks x 4 levels x 40) answered right
            with greedy decoding, at most MAX_NEW new tokens, first line only
    loss  = mean nats per token on fixed FineWeb-Edu text (data/val_docs.jsonl, the lm-tiny validation docs:
            sample-10BT shard 013, part of SmolLM2's pretraining data), FORGET_SEQS sequences of FORGET_LEN tokens
    dloss = loss after post-training - loss of the base model (forgetting; 0 = nothing forgotten)

train.py measures loss before its first update, so dloss needs no second copy of the model.
"""
import json
import os

import torch
import torch.nn.functional as F

import tasks

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODELS = {"135M": "HuggingFaceTB/SmolLM2-135M", "360M": "HuggingFaceTB/SmolLM2-360M",
          "1.7B": "HuggingFaceTB/SmolLM2-1.7B"}
MAX_NEW = 24
FORGET_SEQS, FORGET_LEN = 64, 256


def load(size, device, dtype=None):
    """bf16 on a GPU; fp32 on CPU, where bf16 matmuls are 4-7x slower (measured on an M-series Mac)."""
    dtype = dtype or (torch.float32 if str(device) == "cpu" else torch.bfloat16)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[size])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # on mps the sdpa kernel gives wrong outputs for left-padded rows (they emit EOS at once), so use eager there
    attn = "eager" if str(device).startswith("mps") else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(MODELS[size], dtype=dtype, attn_implementation=attn).to(device)
    model.config.use_cache = True
    return model, tok


_STOPS = {}


def stop_ids(tok):
    """Generation stops at the end of the first line (any token that holds a newline) or at EOS."""
    if tok.name_or_path in _STOPS:
        return _STOPS[tok.name_or_path]
    nl = [i for t, i in tok.get_vocab().items() if "\n" in tok.convert_tokens_to_string([t])]
    _STOPS[tok.name_or_path] = sorted(set(nl + [tok.eos_token_id]))
    return _STOPS[tok.name_or_path]


def generate(model, tok, prompts, device, sample=False, temperature=1.0, max_new=MAX_NEW, chunk=32):
    """Left-padded batch generation, chunk sequences at a time (memory only; the result does not depend on chunk).
    Returns (completion texts, full ids, prompt attention mask, prompt length, completion mask)."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    kw = dict(do_sample=True, temperature=temperature, top_k=0, top_p=1.0) if sample else dict(do_sample=False)
    lp = enc["input_ids"].shape[1]
    outs = []
    for i in range(0, len(prompts), chunk):
        o = model.generate(input_ids=enc["input_ids"][i:i + chunk], attention_mask=enc["attention_mask"][i:i + chunk],
                           max_new_tokens=max_new, eos_token_id=stop_ids(tok), pad_token_id=tok.pad_token_id, **kw)
        outs.append(o[:, lp:])
    width = max(o.shape[1] for o in outs)
    # a chunk shorter than width ended because every row stopped, so the padding lies after each row's stop token
    comp = torch.cat([F.pad(o, (0, width - o.shape[1]), value=tok.pad_token_id) for o in outs])
    out = torch.cat([enc["input_ids"], comp], 1)
    stops = torch.tensor(stop_ids(tok), device=comp.device)
    is_stop = torch.isin(comp, stops)
    # keep tokens up to and including the first stop token
    after = (is_stop.cumsum(1) - is_stop.long()) > 0
    mask = ~after
    texts = tok.batch_decode([c[m] for c, m in zip(comp, mask)], skip_special_tokens=True)
    return texts, out, enc["attention_mask"], lp, mask


@torch.no_grad()
def accuracy(model, tok, device, batch=80):
    """Held-out accuracy: (overall, {task+level: accuracy}, per-item 0/1 list in eval_set() order)."""
    probs = tasks.eval_set()
    free(device)
    hits = []
    for i in range(0, len(probs), batch):
        chunk = probs[i:i + batch]
        texts = generate(model, tok, [p["prompt"] for p in chunk], device)[0]
        hits += [tasks.reward(p, t) for p, t in zip(chunk, texts)]
    cells = {}
    for p, h in zip(probs, hits):
        cells.setdefault(f"{p['task']}{p['level']}", []).append(h)
    return sum(hits) / len(hits), {k: sum(v) / len(v) for k, v in cells.items()}, hits


_CHUNKS = {}


def forget_chunks(tok):
    """FORGET_SEQS x FORGET_LEN tokens of FineWeb-Edu: documents joined by EOS, cut into equal pieces."""
    key = tok.name_or_path
    if key not in _CHUNKS:
        path = os.path.join(DATA, "val_docs.jsonl")
        if not os.path.exists(path):
            raise SystemExit("data/val_docs.jsonl is missing: run python3 prepare_data.py first")
        ids = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                ids += tok(json.loads(line)["text"])["input_ids"] + [tok.eos_token_id]
                if len(ids) >= FORGET_SEQS * FORGET_LEN:
                    break
        _CHUNKS[key] = torch.tensor(ids[:FORGET_SEQS * FORGET_LEN]).view(FORGET_SEQS, FORGET_LEN)
    return _CHUNKS[key]


def free(device):
    if str(device).startswith("mps"):
        torch.mps.empty_cache()
    elif str(device).startswith("cuda"):
        torch.cuda.empty_cache()


@torch.no_grad()
def text_loss(model, tok, device, batch=4):
    """Mean nats per token; the output head runs on one sequence at a time to keep memory small."""
    free(device)
    x = forget_chunks(tok)
    total = n = 0.0
    for i in range(0, len(x), batch):
        b = x[i:i + batch].to(device)
        h = model.model(input_ids=b).last_hidden_state[:, :-1]
        for j in range(len(b)):
            logits = model.lm_head(h[j]).float()
            total += F.cross_entropy(logits, b[j, 1:], reduction="sum").item()
        n += b[:, 1:].numel()
    free(device)
    return total / n
