"""Calibrate a public linear readout and test the eight previously indistinguishable cases."""

import gzip
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from surface_public import (
    DEPTH,
    FIRST,
    LAST,
    WINDOW,
    D,
    context,
    correct,
    directions,
    embeddings,
    load,
    lookup,
    nearest,
    tokenizer,
)

from common import ZOOM, digest, save_json, verify

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "tmp" / "surface"
MODEL = ZOOM / "tmp" / "roberta"
BANK = CACHE / "inverse.npz"
PIN = ROOT / "surface-fit.json"
REV = "adc3b06f79f797d1c575d5479d6f5efe54a9e3b4"
WEIGHTS = {
    "config.json": "64fa58495a722d57609c22f199824bfe98c19be068136a70c268214a08cb8060",
    "model.safetensors": "ac5db66fdcfecb400345d09787b71009d60805ef9883451071669cf951b5e2c7",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "vocab.json": "06b4d46c8e752d410213d9548eb27a54db70fda0319b6271fb8d59dead5e1cab",
}
DATA = {
    "DROP": "3f7b6b8131cd523d4451e98cf24adc53a92519763597261d28ae83f3920849ab",
    "NewsQA": "66bfb10cab2029bbc7d1afaece20c35fac341b1c179d15b70fde22a207f096ae",
}
TRAIN = 32768


def checked():
    for name, value in WEIGHTS.items():
        verify(MODEL / name, value)
    return tokenizer(MODEL)


def rows(name):
    with gzip.open(verify(ZOOM / "tmp" / f"{name}.jsonl.gz", DATA[name]), "rt") as f:
        assert json.loads(next(f))["header"]["dataset"] == name
        for line in f:
            yield json.loads(line)


def encode(tok, text):
    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype="<u2")
    assert tok.decode(ids.tolist(), skip_special_tokens=False) == text
    if np.any((ids < FIRST) | (ids >= LAST)):
        raise ValueError("Unexpected control symbols")
    return ids


def parts(ids, n=24):
    # Encode every accepted integer array using the same two bytes per position.
    raw = np.asarray(ids)
    if raw.ndim != 1 or raw.dtype.kind not in "ui" or np.any((raw < 0) | (raw > 65535)):
        raise ValueError("Noncanonical piece index")
    b = raw.astype("<u2", copy=False).tobytes()
    for i in range(len(ids) - n + 1):
        yield b[2 * i : 2 * (i + n)]


def training(tok):
    occupied = set()
    for r in rows("DROP"):
        occupied.update(parts(encode(tok, r["context"])))
    pieces = []
    seen = set()
    length = 0
    for r in rows("NewsQA"):
        if r["context"] in seen:
            continue
        seen.add(r["context"])
        ids = encode(tok, r["context"])
        if any(s in occupied for s in parts(ids)):
            continue
        pieces.append(ids)
        length += len(ids)
        if length >= TRAIN:
            break
    ids = np.concatenate(pieces)[:TRAIN]
    assert len(ids) == TRAIN and occupied.isdisjoint(parts(ids))
    return ids


def fit_linear(m, ids):
    # Accumulate sufficient statistics without retaining a full private or training state table.
    v = embeddings(m)
    center = v[FIRST:LAST].mean(0, dtype="f8").astype("f4")
    size = D + WINDOW
    xx = np.zeros((size, size))
    xy = np.zeros((size, D))
    xsum = np.zeros(size)
    ysum = np.zeros(D)
    for start in range(0, len(ids), 2048):
        y = v[ids[start : start + 2048]]
        h = context(m, y)
        design = np.column_stack((h, np.eye(WINDOW)[np.arange(len(h)) % WINDOW]))
        xx += design.T @ design
        xy += design.T @ y.astype(float)
        xsum += design.sum(0)
        ysum += y.sum(0, dtype=float)
    xx -= np.outer(xsum, xsum) / len(ids)
    xy -= np.outer(xsum, ysum) / len(ids)
    reg = xx.diagonal().mean() * 0.0001
    w = np.linalg.solve(xx + reg * np.eye(size), xy)
    return dict(
        inverse=w[:D].astype("f4"),
        position=(w[D:] + (ysum - xsum @ w) / len(ids)).astype("f4"),
        center=center,
    )


def reference(m, ids):
    import torch

    rows = []
    with torch.inference_mode():
        for j in range(0, len(ids), WINDOW):
            block = ids[j : j + WINDOW]
            x = torch.tensor([[0, *map(int, block), 2]])
            out = m.roberta(
                input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True
            )
            rows.append(out.hidden_states[DEPTH][0, 1:-1].numpy())
    return np.concatenate(rows)


def objects():
    spec = json.loads(PIN.read_text())
    tok = checked()
    m = load(MODEL)
    with np.load(verify(BANK, spec["sha256"]), allow_pickle=False) as dat:
        p = dict(dat)
    d = lookup(embeddings(m), p["center"])
    return m, tok, p, d


def main():
    from bias_collision import cases

    tok = checked()
    m = load(MODEL)
    v = embeddings(m)
    ids = training(tok)
    print("prepared", len(ids), flush=True)
    t = clock()
    p = fit_linear(m, ids)
    cost = clock() - t
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(BANK, **p)
    d = lookup(v, p["center"])
    print("fitted", round(cost, 3), BANK.stat().st_size, flush=True)
    data = dict(
        public=WEIGHTS,
        revision=REV,
        input_digests=DATA,
        depth=DEPTH,
        window=WINDOW,
        train=len(ids),
        train_digest=hashlib.sha256(ids.tobytes()).hexdigest(),
        assets_bytes=sum((MODEL / k).stat().st_size for k in WEIGHTS),
        fit_s=cost,
        bytes=BANK.stat().st_size,
        sha256=digest(BANK),
        cases={},
    )
    for key, s in cases():
        t = clock()
        target = encode(tok, s)
        h = context(m, v[target])
        x = nearest(directions(h, p), d)
        y = nearest(correct(h, p, m, d), d)
        if key == "000":
            ref = reference(m, target)
            data["reference_max_abs"] = float(np.abs(h - ref).max())
            data["reference_relative"] = float(np.linalg.norm(h - ref) / np.linalg.norm(ref))
            assert data["reference_relative"] < 1e-5
        row = dict(
            n=len(target),
            raw_bytes=len(s.encode()),
            base=int((x == target).sum()),
            fixed=int((y == target).sum()),
            state=hashlib.sha256(h.tobytes()).hexdigest(),
            source=hashlib.sha256(s.encode()).hexdigest(),
            exact=bool(tok.decode(y.tolist(), skip_special_tokens=False) == s),
            elapsed_s=clock() - t,
        )
        data["cases"][key] = row
        print(key, row["n"], row["base"], row["fixed"], row["exact"], row["state"][:8], flush=True)
    data["peak"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save_json(PIN, data)


if __name__ == "__main__":
    main()
