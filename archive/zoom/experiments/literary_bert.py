"""Generate transferable dense evidence features in the separate CPU reference environment."""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
RESULTS = ROOT / "results"
PREFIX = "Represent this sentence for searching relevant passages: "


def prompts(row):
    x, y = row["before"].split(), row["after"].split()
    before = " ".join(x[-68:])
    after = " ".join(y[:68])
    both = " ".join(x[-36:] + ["[MASK]"] + y[:36])
    full = " ".join(x[-125:] + ["[MASK]"] + y[:125])
    return [PREFIX + full, PREFIX + both, PREFIX + before, PREFIX + after, both]


def document(n):
    pos = list(range(0, n - 4, 2))
    if pos[-1] < n - 5:
        pos.append(n - 5)
    return np.array(pos)


class Encoder:
    def __init__(self):
        self.model = AutoModel.from_pretrained(str(CACHE / "bge"), local_files_only=True).eval()
        self.tokenizer = Tokenizer.from_file(str(CACHE / "bge/tokenizer.json"))
        self.tokenizer.no_padding()

    @torch.inference_mode()
    def embed(self, texts, limit, batch=32):
        self.tokenizer.enable_truncation(max_length=limit)
        stage = self.tokenizer.encode_batch(texts)
        work = np.array([len(t.ids) for t in stage])
        ids = np.argsort(work, kind="stable")
        out = np.zeros((len(texts), 384), "f")
        for low in range(0, len(ids), batch):
            sel = ids[low : low + batch]
            x = np.zeros((len(sel), work[sel].max()), np.int64)
            for i, j in enumerate(sel):
                x[i, : work[j]] = stage[j].ids
            t = torch.from_numpy(x)
            h = self.model(input_ids=t, attention_mask=(t != 0).long()).last_hidden_state[:, 0]
            out[sel] = torch.nn.functional.normalize(h.float(), dim=-1).numpy()
        return out, work


def run(net, name):
    with open(RESULTS / "relic_inventory.csv") as f:
        keep = [x for x in csv.DictReader(f) if x["tag"] == name]
    books = json.loads((CACHE / "relic_sources.json").read_bytes())
    queries = json.loads((CACHE / "relic_queries.json").read_bytes())
    times = []
    for title in sorted({x["book"] for x in keep}, key=lambda x: len(books[x])):
        dest = CACHE / f"literary_raw_{name}_{title}.npz"
        idx = np.array([int(x["row"]) for x in keep if x["book"] == title])
        if not dest.exists():
            t0 = time.perf_counter()
            doc = books[title]
            start = document(len(doc))
            px = [" ".join(doc[i : i + 5]) for i in start]
            embeddings, dl = net.embed(px, 224)
            t1 = time.perf_counter()
            q = [x for i in idx for x in prompts(queries[i])]
            query, ql = net.embed(q, 384)
            t2 = time.perf_counter()
            score = (query @ embeddings.T).reshape(len(idx), 5, len(start))
            assert np.isfinite(score).all()
            tmp = dest.with_suffix(".partial.npz")
            np.savez(
                tmp,
                score=score,
                rows=idx,
                start=start,
                dl=dl,
                ql=ql,
                seconds=[t1 - t0, t2 - t1, time.perf_counter() - t2],
                bytes=embeddings.nbytes,
            )
            tmp.replace(dest)
        with np.load(dest) as f:
            assert np.array_equal(f["rows"], idx)
            d, q, match = f["seconds"]
            times.append(
                dict(
                    split=name,
                    book=title,
                    requests=len(idx),
                    windows=len(f["dl"]),
                    doc_tokens=f["dl"].sum(),
                    query_tokens=f["ql"].sum(),
                    write_s=d,
                    encode_s=q,
                    compare_s=match,
                    bytes=int(f["bytes"]),
                )
            )
        print(name, title, len(idx), len(books[title]), round(d, 2), round(q, 2), flush=True)
        with open(RESULTS / f"literary_dense_{name}_time.csv", "w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=times[0].keys())
            out.writeheader()
            out.writerows(times)


if __name__ == "__main__":
    torch.set_num_threads(3)
    model = Encoder()
    for split in sys.argv[1:]:
        run(model, split)
