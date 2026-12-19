"""Run in the separate Transformers reference environment."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder
from transformers import (
    AutoModel,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

torch.set_num_threads(4)
BASE = Path(__file__).resolve().parents[1] / "tmp"


def examples():
    docs = json.loads((BASE / "train.json").read_bytes())["data"][0]["paragraphs"][:10]
    return [(r["qas"][0]["question"], r["context"]) for r in docs]


@torch.inference_mode()
def ref(name):
    folder = str(BASE / name)
    pairs = examples()
    if name in ["ettin", "ettin400"]:
        m = CrossEncoder(folder, device="cpu", local_files_only=True)
        a = m.predict(pairs, show_progress_bar=False)
        print(name, a[:3], flush=True)
        np.save(BASE / (name + "-ref.npy"), a)
        return
    if name == "colbert":
        from sentence_transformers import MultiVectorEncoder

        model = MultiVectorEncoder(folder, device="cpu", local_files_only=True)
        qs = model.encode_query([a for a, b in pairs], show_progress_bar=False)
        ds = model.encode_document([b for a, b in pairs], show_progress_bar=False)
        a = model.similarity(qs, ds)
        print(name, a[:2, :2], qs[0].shape, ds[0].shape, flush=True)
        np.save(BASE / (name + "-ref.npy"), a)
        return
    cls = (
        AutoModel
        if name == "bge"
        else AutoModelForSequenceClassification
        if name == "msmarco"
        else AutoModelForQuestionAnswering
    )
    m = cls.from_pretrained(folder, local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    data = tok(pairs, return_tensors="pt", padding=True, truncation=True, max_length=384)
    output = m(**data)
    if name == "bge":
        v = output.last_hidden_state[:, 0]
    elif name == "msmarco":
        v = output.logits[:, 0]
    else:
        v = torch.stack([output.start_logits, output.end_logits], dim=-1)
    np.savez(BASE / (name + "-ref.npz"), **data, output=v)
    print(name, v.shape, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        ref(name)
