"""Write parsed spectral laws and controls using only projected inputs and public observers."""

import csv
import hashlib
import json
from time import perf_counter

import numpy as np
import phase_static as period
import spectral as law
from common import OUTPUT, TASKS, digest, save_json, verify
from hidden import trajectory_path
from machine import assets, attributes, profiles, tree, words
from phase_data import EXTENTS, HOME, MANIFEST, path

CAPS = (512, 1024, 1536, 2048, 2336)
SPECTRAL = tuple(f"{k}_{j}" for k in ("zoom", "state") for j in law.FAMILIES)
OTHERS = ("tree_0", "tree_1", "period")
TABLE = HOME / "prior.npz"
INFO = OUTPUT / "phase-prior.json"
D = law.D


def prior():
    info = json.loads(INFO.read_text())
    return verify(TABLE, info["sha256"])


def train_prior():
    hashes = json.loads((OUTPUT / "states-train.json").read_text())
    z = np.concatenate(
        [np.load(verify(trajectory_path(t, "train"), hashes[str(t)]["sha256"])) for t in TASKS]
    )
    head = np.load(assets.head())
    ids, _ = attributes.infer(z, head)
    f, idx, c = np.unique(ids, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-c, kind="stable")
    means = np.stack([z[idx == j].mean(axis=0) for j in order]).astype("<f2")
    symbols = f[order].astype(np.int8)
    np.testing.assert_array_equal(attributes.infer(means.astype(float), head)[0], symbols)
    HOME.mkdir(exist_ok=True, parents=True)
    np.savez(TABLE, symbols=symbols, centers=means)
    save_json(
        INFO,
        dict(rows=len(z), entries=len(symbols), bytes=TABLE.stat().st_size, sha256=digest(TABLE)),
    )


def normalized_power(x):
    v = np.sum(law.transform(x) ** 2, axis=1)
    return v / v.sum() if v.sum() else v


def averaged(x, width):
    return attributes.means(x, width)[np.arange(len(x)) // width]


def ranking(y, fields, word):
    state = normalized_power(y)
    p = profiles.profile("semantic_zoom").weights
    rank = p["state"] * state
    rank += (p["early"] + p["facts"]) * normalized_power(
        np.column_stack(
            [np.eye(k + 1)[col + 1] for k, col in zip(attributes.WIDTHS, fields.T, strict=True)]
        )
    )
    rank += p["polarity"] * normalized_power((fields[:, 0:1] == 1).astype(float))
    word_ids = words.predict(y, word)
    # Summing the powers of slots is equivalent to one concatenated one-hot matrix.
    # Each slot has exactly one present class, padding included.
    rank += p["wording"] * np.mean(
        [normalized_power(np.eye(len(word["vocab"]))[col]) for col in word_ids.T], axis=0
    )
    rank += p["scales"] * np.mean([normalized_power(averaged(y, w)) for w in (4, 16, 64)], axis=0)
    return {"zoom": np.argsort(-rank, kind="stable"), "state": np.argsort(-state, kind="stable")}


def cases():
    with MANIFEST.open(newline="") as stream:
        return list(csv.DictReader(stream))


def caps(n):
    return CAPS if n == EXTENTS[-1] * law.M else (1024,)


def methods(cap):
    return [k for k in SPECTRAL + OTHERS if not k.startswith("state_") or cap == 2048]


def encode(y, k, cap, order, fields):
    kind = k.split("_")[0]
    start = perf_counter()
    if kind == "tree":
        j = int(k.split("_")[1])
        table = assets.parameters(f"tree-{j:02d}", "reader")["table"]
        data = tree.write(y, cap, j, 0, table)
        stats = dict(used=len(data))
        data = data.ljust(cap, b"\0")
    elif kind == "period":
        data, loss = period.encode(fields, cap)
        assert np.sum(period.read(data) != fields) == loss
        stats = dict(
            used=period.HEADER.size + period.HEADER.unpack_from(data)[6], symbol_errors=loss
        )
    else:
        bits = 4
        family = k.split("_")[1]
        ids = order[kind][: law.choices(len(y), cap, bits)]
        theta = law.inverse(y, ids, family)
        data = law.encode(theta, ids, len(y), cap, bits, family, 0 if kind == "zoom" else 1)
        elapsed = perf_counter() - start
        ff, n, sel, rounded = law.read(data)
        assert ff == family and n == len(y) and np.array_equal(sel, np.sort(ids))
        raw = law.endpoint(law.expand(theta, ids, len(y)), family)
        projection_error = np.linalg.norm(law.transform(y - raw)[ids])
        stats = dict(
            used=law.HEADER.size + len(ids) * 16,
            modes=len(ids),
            projected_miss=projection_error,
            prequant_sq=np.sum((y - raw) ** 2),
            rounding_l2=np.linalg.norm(rounded - theta[np.argsort(ids)]),
            captured_sq=np.sum(law.transform(y)[ids] ** 2),
        )
    if len(data) != cap:
        raise ValueError("Unexpected record size")
    return data, dict(
        method=k,
        cap=cap,
        sha256=hashlib.sha256(data).hexdigest(),
        seconds=elapsed if kind in ("zoom", "state") else perf_counter() - start,
        **stats,
    )


def location(key, cap, method):
    return HOME / "records" / f"{key}-{cap}-{method}.bin"


def write(case, head, word):
    key = case["key"]
    meta = HOME / "logs" / (key + ".json")
    if meta.exists():
        for item in json.loads(meta.read_text()):
            verify(location(key, item["cap"], item["method"]), item["sha256"])
        return
    y = np.load(verify(path(key), case["sha256"]))
    t = perf_counter()
    fields, _ = attributes.infer(y, head)
    order = ranking(y, fields, word)
    inspect = perf_counter() - t
    rows = []
    for cap in caps(len(y)):
        for method in methods(cap):
            data, row = encode(y, method, cap, order, fields)
            dest = location(key, cap, method)
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data)
            rows.append(dict(input=key, inspection_s=inspect, **row))
    save_json(meta, rows)
    print("saved", key, len(rows), round(perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    if not INFO.exists():
        train_prior()
    prior()
    h = np.load(assets.head())
    with np.load(assets.word_head()) as bag:
        w = dict(bag)
    for case in cases():
        write(case, h, w)
