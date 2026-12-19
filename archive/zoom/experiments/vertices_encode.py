"""Recreate the frozen late-interaction reference in the reference interpreter."""

import argparse
import csv
import json
import shutil
import time

import numpy as np
import torch
from safetensors import safe_open
from sentence_transformers import MultiVectorEncoder

from src.data import RESULTS, ROOT
from src.edge_data import digest
from src.vertex_data import (
    FOLDER,
    MODEL,
    D,
    N,
    catalogue,
    check,
    earlier,
    ensure_sources,
    load,
    ptr,
    questions,
    score,
    signature,
    source,
    text,
    titles,
)


def encoder():
    ensure_sources()
    model = MultiVectorEncoder(str(MODEL), device="cpu", local_files_only=True)
    with safe_open(MODEL / "model.safetensors", framework="pt", device="cpu") as f:
        weight = f.get_tensor("linear.weight")
        if tuple(weight.shape) != (D, 384) or not torch.equal(weight, model[1].linear.weight):
            raise ValueError("Wrong pretrained token projection")
    return model


def ready(split):
    if split == "train":
        return
    gate = ROOT / ("VERTICES-MENU.sha256" if split == "val" else "VERTICES-CHOICES.sha256")
    if not gate.exists():
        raise ValueError("Freeze the next set of comparisons first")
    items = gate.read_text().splitlines()
    if not items:
        raise ValueError("Empty gate")
    for item in items:
        sha, path = item.split("  ", 1)
        if digest(ROOT / path) != sha:
            raise ValueError("Inputs changed after freeze")


def norm_error(x):
    delta = np.abs(np.linalg.norm(x, axis=-1) - 1.0)
    if not np.isfinite(x).all() or delta.max() > 3e-6:
        raise ValueError("Unexpected token projection")
    return float(delta.max())


def save(b, kind, path, metrics):
    row = dict(
        book=b,
        kind=kind,
        **metrics,
        source=digest(text(b)),
        record=digest(path),
        earlier=digest(earlier(b)),
    )
    file = signature(b, kind)
    stage = file.with_suffix(".stage")
    stage.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    stage.replace(file)
    return row


def as_numpy(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


@torch.inference_mode()
def write_docs(net, b, r):
    path = source(b)
    if signature(b).exists():
        return check(b, "docs")
    if path.exists() or shutil.disk_usage(FOLDER).free < (3 * 1024**3 + 2 * D * r["work"]):
        raise ValueError("Existing unsealed input or insufficient scratch space")
    p = ptr(b)
    docs = json.loads(text(b).read_bytes())["docs"]
    if len(docs) != r["docs"] or len(p) != len(docs) + 1 or p[-1] != r["work"]:
        raise ValueError("Original sizes changed")
    file = path.with_suffix(".new.npy")
    start = time.perf_counter()
    d = np.lib.format.open_memmap(file, mode="w+", dtype="<f2", shape=(r["work"], D))
    norm = 0.0
    for j in range(0, len(docs), 768):
        values = net.encode_document(docs[j : j + 768], batch_size=16, show_progress_bar=False)
        idx = slice(j, j + len(values) + 1)
        np.testing.assert_array_equal(np.diff(p[idx]), np.array([len(z) for z in values]))
        matrix = np.vstack([as_numpy(z) for z in values]).astype("f")
        norm = max(norm, norm_error(matrix))
        d[p[j] : p[j + len(values)]] = matrix
        if j > 0 and j % (6 * 768) == 0:
            print("  docs", b, j, len(docs), round(time.perf_counter() - start, 2), flush=True)
    d.flush()
    del d
    file.replace(path)
    elapsed = time.perf_counter() - start
    return save(
        b,
        "docs",
        path,
        dict(
            paragraphs=len(docs),
            positions=int(p[-1]),
            norm=norm,
            stored=int(p[-1]) * D * 2,
            seconds=elapsed,
        ),
    )


def rank_index(x):
    return np.argsort(-x, axis=1, kind="stable")[:, :8]


@torch.inference_mode()
def write_asks(net, b, r):
    if signature(b, "ask").exists():
        return check(b, "ask")
    if questions(b).exists():
        raise ValueError("Unsealed query file")
    docs = load(b)
    raw = json.loads(text(b).read_bytes())["questions"]
    now = time.perf_counter()
    rows = net.encode_query(raw, batch_size=32, show_progress_bar=False)
    q = np.stack([as_numpy(z) for z in rows]).astype("<f4")
    elapsed = time.perf_counter() - now
    if q.shape != (r["n"], N, D):
        raise ValueError("Wrong number of query tokens")
    norm = norm_error(q)
    with np.load(earlier(b), allow_pickle=False) as f:
        expected = f["scores"]
    start = time.perf_counter()
    result = score(q, docs, ptr(b))
    within = time.perf_counter() - start
    aa = rank_index(expected)
    bb = rank_index(result)
    change = int(np.any(aa != bb, axis=1).sum())
    sets = int(np.any(np.sort(aa, axis=1) != np.sort(bb, axis=1), axis=1).sum())
    max_delta = float(np.abs(result - expected).max())
    rmse = float(np.sqrt(np.mean((result - expected) ** 2)))
    if max_delta > 0.02 or expected.shape != result.shape:
        raise ValueError("Changes exceed half-precision screening allowance")
    file = questions(b).with_suffix(".new.npy")
    np.save(file, q, allow_pickle=False)
    file.replace(questions(b))
    return save(
        b,
        "ask",
        questions(b),
        dict(
            n=len(q),
            norm=norm,
            seconds=elapsed,
            verify=within,
            score_max=max_delta,
            rmse=rmse,
            order_change=change,
            set_change=sets,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "val", "test"))
    parser.add_argument("kind", choices=("docs", "ask"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.kind == "ask":
        ready(args.split)
    FOLDER.mkdir(exist_ok=True, parents=True)
    inputs = catalogue()
    titles_to_do = titles(args.split)[: args.limit]
    t = time.perf_counter()
    net = encoder()
    print("verified model", round(time.perf_counter() - t, 3), flush=True)
    rows = []
    for b in titles_to_do:
        row = (write_docs if args.kind == "docs" else write_asks)(net, b, inputs[b])
        rows.append(row)
        print(
            args.split,
            b,
            args.kind,
            round(row["seconds"], 3),
            round(time.perf_counter() - t, 2),
            row.get("score_max", ""),
            row.get("set_change", ""),
            flush=True,
        )
    if args.limit is None:
        file = RESULTS / f"vertices_{args.split}_{args.kind}.csv"
        with file.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
