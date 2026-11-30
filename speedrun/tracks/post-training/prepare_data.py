"""Download what the post-training track needs (nothing of it goes in git).

    python3 prepare_data.py               # FineWeb-Edu text for forgetting + SmolLM2-135M
    python3 prepare_data.py 360M 1.7B     # also the larger base models

data/val_docs.jsonl is the lm-tiny validation text (first 1,000 documents of FineWeb-Edu sample-10BT shard 013),
from huggingface.co/datasets/vukrosic/training-law-speedrun, checked by sha256. The models go to the usual
Hugging Face cache. Behind a proxy, set HTTPS_PROXY first.
"""
import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
sys.path.insert(0, HERE)


def main():
    from huggingface_hub import hf_hub_download, snapshot_download
    import eval as ev
    os.makedirs(DATA, exist_ok=True)
    dst = os.path.join(DATA, "val_docs.jsonl")
    if not os.path.exists(dst):
        sums = open(hf_hub_download("vukrosic/training-law-speedrun", "SHA256SUMS", repo_type="dataset")).read()
        want = {line.split()[1]: line.split()[0] for line in sums.splitlines() if line.strip()}["val_docs.jsonl"]
        src = hf_hub_download("vukrosic/training-law-speedrun", "val_docs.jsonl", repo_type="dataset")
        got = hashlib.sha256(open(src, "rb").read()).hexdigest()
        if got != want:
            raise SystemExit(f"val_docs.jsonl sha256 {got} != {want}")
        shutil.copy(src, dst)
    print("ok   data/val_docs.jsonl")
    for size in ["135M"] + sys.argv[1:]:
        snapshot_download(ev.MODELS[size], allow_patterns=["*.json", "*.safetensors", "*.txt"])
        print(f"ok   {ev.MODELS[size]}")


if __name__ == "__main__":
    main()
