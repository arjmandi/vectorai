"""Prepare the multilingual NLI checkpoint for local verification and the MLX port."""

import hashlib
import json
import sys
from pathlib import Path

from .fetch import CACHE, download, sha

HOME = CACHE / "nli"
VERSION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
BASE = "https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/resolve/" + VERSION + "/"


def fetch():
    for name, (n, check) in json.loads(
        Path(__file__).with_name("nli_checks.json").read_bytes()
    ).items():
        p = download(BASE + name, HOME / name)
        assert p.stat().st_size == n
        z = (
            sha(p)
            if len(check) == 64
            else hashlib.sha1(f"blob {n}\x00".encode() + p.read_bytes()).hexdigest()
        )
        if z != check:
            raise ValueError(f"Digest mismatch {name}")
        print(name, n, flush=True)


def reference():
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForSequenceClassification
    from transformers.models.deberta_v2.modeling_deberta_v2 import make_log_bucket_position

    torch.set_num_threads(1)
    model = AutoModelForSequenceClassification.from_pretrained(HOME, local_files_only=True)
    model.eval()
    tok = Tokenizer.from_file(str(HOME / "tokenizer.json"))
    pairs = [
        ("The books were returned on Tuesday.", "The books were returned."),
        ("Mira invited Jules, who declined.", "Jules invited Mira."),
        ("小王离开了北京。", "小王没有离开北京。"),
        ("小王去看望朋友。", "他去了图书馆。"),
        (
            "By the last day the first permit still had not been granted. " * 29,
            "They had received the permit.",
        ),
        ("It was December when he arrived. " * 45, "The arrival was in winter."),
        ("The inspection is due on Monday.", "The inspection will take place on Tuesday."),
    ]
    data = [tok.encode(a, b).ids for a, b in pairs]
    tok.no_padding()
    n = max(map(len, data))
    x = torch.zeros((len(data), n), dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, rec in enumerate(data):
        x[i, : len(rec)] = torch.tensor(rec)
        mask[i, : len(rec)] = 1
    r = torch.arange(-511, 512, dtype=torch.long)
    with torch.inference_mode():
        logits = model(input_ids=x, attention_mask=mask).logits.numpy()
        positions = make_log_bucket_position(r, 256, 512).numpy()
    np.savez(HOME / "example.npz", ids=x.numpy(), mask=mask.numpy(), logits=logits)
    np.save(HOME / "buckets.npy", positions)
    print(x.shape, logits, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"fetch": fetch, "reference": reference}[job]()
