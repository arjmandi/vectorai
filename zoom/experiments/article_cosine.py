"""Independent, frozen evaluation encoder. No feature or training label comes from it."""

import argparse
import csv
import hashlib
import json
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModel

from .literary_bert import CACHE, RESULTS

PANELS = {
    "outline": (
        ["reading_future", "reading_transfer"],
        [
            "strict",
            "local",
            "same_free",
            "free",
            "capped",
            "matched",
            "fold",
            "before",
            "before_free",
        ],
    ),
    "article": (
        ["article_unseen", "article_outside", "article_transfer"],
        [
            "strict",
            "local",
            "expanded",
            "same_free",
            "free",
            "capped",
            "matched",
            "fold",
            "old",
            "old_free",
            "shuffled",
            "step",
            "no_flow",
        ],
    ),
}


def inventory(part, arms):
    if part.startswith("reading_"):
        file = RESULTS / f"outline_{part.removeprefix('reading_')}_paths.json"
        values = {}
        for d in json.loads(file.read_bytes()):
            values.setdefault(d["id"], {})[d["method"]] = d["path"]
    else:
        file = RESULTS / f"{part}_plans.json"
        values = {a["id"]: a["paths"] for a in json.loads(file.read_bytes())}
    docs = json.loads((CACHE / f"sci-{part}.json").read_bytes())
    assert len(docs) == len(values)
    keys = {}

    def index(text):
        return keys.setdefault(text, len(keys))

    target = []
    method = []
    for r in docs:
        target.append([index(t) for t in r["targets"]])
        paths = values[r["id"]]
        method.append(
            [[index(" ".join(r["sentences"][i] for i in v)) for v in paths[key]] for key in arms]
        )
    return list(keys), np.array(target), np.array(method), [d["source"] for d in docs]


class Independent:
    def __init__(self):
        home = CACHE / "sentencecheck"
        self.t = Tokenizer.from_file(str(home / "tokenizer.json"))
        self.t.no_padding()
        self.t.no_truncation()
        self.net = AutoModel.from_pretrained(home, local_files_only=True).eval()

    @torch.inference_mode()
    def embed(self, texts, batch=40):
        ids = self.t.encode_batch(texts, add_special_tokens=False)
        owner = []
        chunks = []
        pads = 0
        for i, rec in enumerate(ids):
            row = rec.ids
            for j in range(0, max(1, len(row)), 254):
                owner.append(i)
                chunks.append([101, *row[j : j + 254], 102])
                pads += int(j != 0)
        length = np.array(list(map(len, chunks)))
        order = np.argsort(length, kind="stable")
        z = np.empty((len(order), 384), "f")
        for i in range(0, len(order), batch):
            sel = order[i : i + batch]
            x = np.zeros((len(sel), length[sel[-1]]), np.int64)
            for k, r in enumerate(sel):
                x[k, : length[r]] = chunks[r]
            a = torch.from_numpy(x)
            h = self.net(input_ids=a, attention_mask=(a != 0).long()).last_hidden_state
            z[sel] = (h * (a != 0)[:, :, None]).sum(1).numpy()
        vectors = np.zeros((len(ids), 384), "d")
        np.add.at(vectors, np.asarray(owner), z)
        return (
            vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1.0e-14)
        ).astype("f"), pads


def save(name, rows):
    with open(RESULTS / (name + ".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(net, name):
    panels, arms = PANELS[name]
    parts = []
    source = []
    scores = []
    log = []
    for part in panels:
        x, t, v, s = inventory(part, arms)
        start = time.perf_counter()
        vectors = []
        extra = 0
        for j in range(0, len(x), 1024):
            items = x[j : j + 1024]
            key = hashlib.sha256(json.dumps(items).encode()).hexdigest()
            path = CACHE / f"similarity-{part}-{j}.npz"
            if path.exists():
                with np.load(path) as f:
                    assert f["key"].item() == key
                    a, m = f["vec"], int(f["extra"])
            else:
                a, m = net.embed(items)
                np.savez(path, key=key, vec=a, extra=m)
            extra += m
            vectors.append(a)
            print(name, part, j, len(x), extra, round(time.perf_counter() - start, 1), flush=True)
        mat = np.concatenate(vectors)
        scores.append((mat[t][:, None, :, :] * mat[v]).sum(-1))
        parts.extend([part] * len(t))
        source.extend(s)
        log.append(
            dict(
                part=part,
                n=len(t),
                texts=len(x),
                chunks=len(x) + extra,
                elapsed=time.perf_counter() - start,
            )
        )
    y = np.concatenate(scores)
    np.savez_compressed(
        RESULTS / f"{name}_independent.npz",
        y=y,
        parts=np.array(parts),
        source=np.array(source),
        arms=np.array(arms),
    )
    rows = []
    diff = []
    for label in ["all", *panels, *sorted(set(source))]:
        ix = (
            np.arange(len(y))
            if label == "all"
            else np.flatnonzero((np.asarray(parts) == label) | (np.asarray(source) == label))
        )
        u = y[ix].astype("d")
        rng = np.random.default_rng(9987)
        draws = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=3000).astype("d") / len(u)
        mean = u.mean(0)
        small = draws @ u.mean(2)
        for k, arm in enumerate(arms):
            rows.append(
                dict(
                    group=label,
                    n=len(u),
                    method=arm,
                    macro=mean[k].mean(),
                    short=mean[k, 0],
                    medium=mean[k, 1],
                    long=mean[k, 2],
                )
            )
            for ref in ["strict", "fold"]:
                j = arms.index(ref)
                if j == k:
                    continue
                lo, hi = np.quantile(small[:, j] - small[:, k], [0.025, 0.975])
                diff.append(
                    dict(
                        group=label,
                        n=len(u),
                        method=ref,
                        control=arm,
                        delta=(mean[j] - mean[k]).mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    save(name + "_independent", rows)
    save(name + "_independent_diff", diff)
    save(name + "_independent_time", log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("names", nargs="+", choices=list(PANELS))
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    model = Independent()
    for name in a.names:
        run(model, name)
