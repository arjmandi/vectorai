"""Shared numeric receipts for the primary bookfield reader on complete editions."""

import csv
import hashlib
import importlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CACHE = ROOT / "tmp"
HOME = CACHE / "book_roots"
VOLUMES = CACHE / "hop" / "volumes"
OLD = ROOT.parent / "bookfield"
MINI = OLD / "tmp" / "minilm"
SPANS = (1, 4, 16, 64)
BOOKS = tuple(range(24, 44))
NODES = (2, 3, 5, 9, 17, 33, 65, 257, 65537)
BASE = ("BOOK-ROOTS-PLAN", "NOVEL-CONTROLS-INPUTS", "BOOK-ROOTS-ORIGINAL", "BOOK-ROOTS-WRITE-CODE")


def check(ok, *why):
    if not ok:
        raise ValueError(why or ("Nonlinear transfer check failed",))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(data):
    h = hashlib.sha256()
    for k in sorted(data):
        a = np.asarray(data[k])
        check(not a.dtype.hasobject)
        h.update(repr((k, a.dtype.str, a.shape)).encode() + b"\n")
        h.update(a.tobytes())
    return h.hexdigest()


def seals(*kinds):
    for k in kinds:
        z = (ROOT / (k + ".sha256")).read_text().splitlines()
        check(z, k)
        for line in z:
            code, f = line.split("  ", 1)
            check(code == sha(ROOT / f), k, f)


def rows(key):
    with (OUT / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(key, rows_out, mode):
    check(mode in ("export", "verify", "replay") and rows_out)
    check(all(list(z) == list(rows_out[0]) for z in rows_out))
    name = "book_roots_" + key
    dest = OUT / (name + ".csv")
    b = io.StringIO(newline="")
    fp = csv.DictWriter(b, fieldnames=list(rows_out[0]), lineterminator="\n")
    fp.writeheader()
    fp.writerows(rows_out)
    if mode == "export" and not dest.exists():
        with dest.open("xb") as f:
            f.write(b.getvalue().encode())
    if mode != "replay":
        check(dest.read_bytes() == b.getvalue().encode(), dest)
        return
    for i, (orig, new) in enumerate(
        zip(rows(name), csv.DictReader(io.StringIO(b.getvalue())), strict=True)
    ):
        check(list(orig) == list(new))
        for k, x in orig.items():
            val = new[k]
            if x != val:
                check(not (x.lstrip("-").isdigit() and val.lstrip("-").isdigit()), dest, k, i)
                check(np.isclose(float(x), float(val), rtol=3e-9, atol=5e-9), dest, k, i, x, val)


def original(*names):
    sys.path.insert(0, str(ROOT.parent))
    try:
        modules = [importlib.import_module("bookfield.src." + k) for k in names]
        for m, k in zip(modules, names, strict=True):
            check(Path(m.__file__).resolve() == OLD / "src" / (k + ".py"))
        return modules
    finally:
        sys.path.pop(0)


def guard(roots, allowed):
    """Exclude undeclared inputs from the two data directories in a fresh process."""

    def inspect(event, args):
        if event == "open" and not isinstance(args[0], int):
            q = Path(os.fsdecode(args[0])).resolve()
            if any(q.is_relative_to(r) for r in roots):
                check(any(q == v or q.is_relative_to(v) for v in allowed), "Unexpected input", q)

    sys.addaudithook(inspect)


def source(b):
    check(b in BOOKS)
    return VOLUMES / f"source-{b}.json"


def folder(stage):
    return HOME / stage


def dest(stage, b):
    check(b in BOOKS)
    return folder(stage) / f"{b}.npz"


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def save(path, data, act):
    check(act in ("export", "verify"))
    stamp(data)
    if act == "export" and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        writing = path.with_suffix(".pending")
        with writing.open("xb") as f:
            np.savez_compressed(f, **data)
        writing.replace(path)
    x = read(path)
    check(set(x) == set(data))
    for k, y in x.items():
        check(y.dtype == data[k].dtype and np.array_equal(y, data[k]), path, k)


def publish(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    s = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    if not path.exists():
        writing = path.with_suffix(".part")
        with writing.open("x") as f:
            f.write(s)
        writing.replace(path)
    check(path.read_text() == s, path)


def receipt(key, b):
    return folder("receipts") / f"{key}-{b}.json"


def on_disk(key, b):
    return json.loads(receipt(key, b).read_text())


def mini_meta():
    pin = rows("book_roots_encoder")
    check(set(v["name"] for v in pin) == set(p.name for p in MINI.iterdir()))
    for v in pin:
        p = MINI / v["name"]
        check(sha(p) == v["sha"] and p.stat().st_size == int(v["bytes"]))


def census():
    d = {int(r["book"]): r for r in rows("novel_controls_inputs")}
    check(tuple(d) == BOOKS and sum(int(v["wordpieces"]) for v in d.values()) == 6266923)
    return d


def prepare(groups, limit):
    check(len(groups) > 0 and limit >= 1 and min(map(len, groups)) > 0)
    sequences = [g[i : i + limit] for g in groups for i in range(0, len(g), limit)]
    count = np.asarray([(len(g) + limit - 1) // limit for g in groups], dtype="i")
    sides = np.r_[0, np.cumsum(count)]
    lengths = np.array(list(map(len, sequences)), dtype="i")
    check(len(sequences) == sides[-1] and lengths.min() > 0 and lengths.max() <= limit)
    check(np.array_equal(np.add.reduceat(lengths, sides[:-1]), list(map(len, groups))))
    return sequences, sides, lengths


def aggregate(sums, sides, counts):
    check(sums.ndim == 2 and sums.shape[0] == len(counts) == sides[-1])
    check(sides[0] == 0 and (np.diff(sides) > 0).all() and (counts > 0).all())
    total = np.add.reduceat(sums, sides[:-1], axis=0)
    mean = total / np.add.reduceat(counts, sides[:-1])[:, None].astype(sums.dtype)
    norm = np.linalg.norm(mean, axis=1, keepdims=True)
    check(np.isfinite(norm).all() and norm.min() > 1e-8)
    return mean / norm


def links(c, block):
    check(c.ndim == 2 and len(c) > 1 and block > 0)
    order = []
    for i in range(0, len(c), block):
        part = c[i : i + block] @ c.T
        idx = np.arange(len(part))
        part[idx, idx + i] = -np.inf
        order.append(part.argmax(1))
    other = np.concatenate(order)
    idx = np.arange(len(c))
    return np.stack(
        (idx, np.maximum(0, idx - 1), np.minimum(len(c) - 1, idx + 1), other), axis=1
    ).astype("uint32")


def level(h, span, mem, block=256):
    check(span in SPANS and len(h) > span)
    chapter = np.ones(len(h), dtype="uint16")
    if span > 1:
        return mem.encode_level(h, chapter, span)
    mean = mem.unit(h)
    code = mem.pack(mean @ mem.rotation())
    c = mem.unit(mem.coefficients(code))
    idx = np.arange(len(h), dtype="uint32")
    return mem.Level(code, links(c, block), idx.copy(), idx, idx + 1, chapter)


def unpack(d, mem, span):
    keys = ("code", "edges", "anchors", "first", "end", "chapter")
    obj = mem.Level(**{k: d[f"{k}_{span}"] for k in keys})
    check(len(obj.code) == (len(d["words"]) + span - 1) // span)
    check(np.array_equal(obj.first, np.arange(len(obj.code)) * span))
    check(np.array_equal(obj.end, np.minimum(len(d["words"]), obj.first + span)))
    check((obj.anchors >= obj.first).all() and (obj.anchors < obj.end).all())
    check((obj.edges < len(obj.code)).all())
    return obj


def encoded(b, stages):
    info = on_disk("write", b)
    q = {}
    for s in stages:
        p = dest(s, b)
        check(sha(p) == info["record"][s + "_sha"])
        a = read(p)
        check(stamp(a) == info["record"][s + "_values"])
        q[s] = a
    return q
