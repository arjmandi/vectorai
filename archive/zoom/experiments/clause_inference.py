"""Replay selected shared checkpoints, including convergence, cut and duplicate audits."""

import csv
import json
import sys
import time

import numpy as np

from src.clause_data import CACHE, RESULTS, Library, batches, digest, raw, read


def write(name, items):
    with open(RESULTS / (name + ".csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=items[0])
        w.writeheader()
        w.writerows(items)


def inventory(book, lib):
    total = [len(d["text"].split()) for d in raw(book.name)["documents"]]
    other = []
    for d in raw(book.name)["documents"]:
        starts = [0] + [v for u, v in d["spans"]]
        ends = [u for u, v in d["spans"]] + [len(d["text"])]
        other.append(sum(len(d["text"][i:j].split()) for i, j in zip(starts, ends, strict=True)))
    earlier = set()
    for prev in ("train", "dev", "test"):
        if prev == book.name:
            break
        ref = read(prev)
        assert ref.claims == book.claims
        earlier.update(map(digest, ref.text))
    seen = [digest(t) for t in book.text]
    lengths = np.array(list(map(len, lib.raw)))
    return dict(
        split=book.name,
        documents=len(book),
        questions=len(book) * len(book.keys),
        spans=book.ptr[-1],
        source_words=sum(total),
        unassigned_words=sum(other),
        charges=book.words.sum(),
        blank=sum(not t.strip() for t in book.spans),
        duplicate=len(seen) - len(set(seen)),
        prior_exact=sum(t in earlier for t in seen),
        max_tokens=lengths.max(),
        cuts=(lengths > 510).sum(),
        cut_tokens=np.maximum(0, lengths - 510).sum(),
    )


def restore(key):
    from safetensors.torch import load_file

    from src.clause_net import Shared

    net = Shared()
    net.load_state_dict(load_file(CACHE / f"shared-{key}.safetensors"), strict=True)
    return net.eval()


def run(name):
    import torch

    from src.clause_net import predict

    if name not in ("dev", "test"):
        raise ValueError("use dev or test")
    torch.set_num_threads(2)
    book = read(name)
    tic = time.perf_counter()
    lib = Library(book)
    price = time.perf_counter() - tic
    items = [inventory(book, lib)]
    if name == "dev":
        train = read("train")
        items.insert(0, inventory(train, Library(train)))
    write(f"clause_data_{name}", items)
    choices = json.loads((CACHE / "shared-epochs.json").read_text())
    summary = []
    for key in ["mean", "map"]:
        setup = time.perf_counter()
        net = restore(key)
        elapsed = time.perf_counter() - setup
        for direction in ("normal", "reverse") if key == "mean" else ("normal",):
            t0 = time.perf_counter()
            b = batches(lib.project(reverse=direction == "reverse"))
            t1 = time.perf_counter()
            score = predict(net, b, book.ptr[-1])
            t2 = time.perf_counter()
            row = dict(
                key=key,
                direction=direction,
                epoch=choices[key],
                tokenize_s=price,
                model_s=elapsed,
                group_s=t1 - t0,
                read_s=t2 - t1,
                tokens=sum(len(p) for g in b for p in g),
                padded=sum(len(g) * max(map(len, g)) for g in b),
                views=sum(map(len, b)),
                batches=len(b),
                documents=len(book),
                topics=len(book.keys),
                parameters=sum(p.numel() for p in net.parameters()),
            )
            np.save(CACHE / f"shared-{name}-{key}-{direction}.npy", score, allow_pickle=False)
            summary.append(row)
            print(key, direction, row, flush=True)
        del net
    write(f"clause_inference_{name}", summary)


if __name__ == "__main__":
    run(sys.argv[1])
