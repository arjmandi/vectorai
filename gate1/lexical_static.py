"""Static writers for natural text. Inputs are continuous states, never test identities."""

import json

import numpy as np
import partition
import word_prefix
from common import OUTPUT, digest, save_array, save_json, verify
from lexical_data import ASSETS, HELD, TRAIN, states
from lexical_fit import panel, write
from record import Payload, restore
from static import assign, best, centroid, kmeans, mean_record, position_svd, rrse, vq_records
from word_prefix import LENGTHS

PREFIX = ASSETS / "prefix.npy"
METHODS = ("mean", "local_vq", "scalar", "svd", "radix", "prefix")


def code_path(k):
    return ASSETS / f"radix-{k}.npy"


def alphabet(n, cap):
    k = 2
    while partition.HEADER.size + partition.cost(n, k + 1) <= cap:
        k += 1
    if partition.HEADER.size + partition.cost(n, k) > cap:
        raise ValueError("No feasible code")
    return k


def choose(x, table, bits):
    # For each length, only the least-distorting centroid can ever be optimal.
    if bits < int(LENGTHS.min()) * len(x):
        raise ValueError("Prefix code is too long")
    lengths = np.unique(LENGTHS)
    dist = np.sum(table**2, axis=1) - 2 * x @ table.T
    nearest = np.stack(
        [np.flatnonzero(LENGTHS == b)[dist[:, LENGTHS == b].argmin(axis=1)] for b in lengths],
        axis=1,
    )
    sub = np.take_along_axis(dist, nearest, axis=1)
    # The rate is nonincreasing with the multiplier (the minimum of affine forms).
    lo, hi = 0.0, float(np.ptp(sub, axis=1).max() + 1.0)

    def select(lam):
        return np.argmin(sub + lengths * lam, axis=1)

    if lengths[select(0.0)].sum() <= bits:
        hi = 0.0
    else:
        for _ in range(24):
            mid = (lo + hi) * 0.5
            if lengths[select(mid)].sum() <= bits:
                hi = mid
            else:
                lo = mid
    idx = nearest[np.arange(len(x)), select(hi)]
    if LENGTHS[idx].sum() > bits:
        raise ArithmeticError("Rate search failed")
    return idx, hi


def train_prefix(x):
    k = len(LENGTHS)
    table, counts, _ = kmeans(x, k, 55134)
    table = table[np.argsort(-counts)]
    last = None
    curve = []
    for _ in range(18):
        idx, lam = choose(x, table, int(2.65 * len(x)))
        table, _ = centroid(x, idx, k, table)
        curve.append({"rrse": rrse(x, table[idx]), "lambda": lam, "bits": int(LENGTHS[idx].sum())})
        if last is not None and np.array_equal(last, idx):
            break
        last = idx
    return table.astype("<f2"), curve


def entry(file, **kwargs):
    return {"bytes": file.stat().st_size, "sha256": digest(file), **kwargs}


def train():
    x = np.concatenate([states(b) for b in TRAIN])
    table, curve = train_prefix(x)
    save_array(PREFIX, table)
    out = {"prefix": entry(PREFIX, curve=curve)}
    # Common set chosen from rates alone.
    for k in (5, 6, 7):
        path = code_path(k)
        table, _, _ = kmeans(x, k, 19150 + k)
        save_array(path, table.astype("<f2"))
        out[str(k)] = entry(path)
    save_json(OUTPUT / "lexical-dicts.json", out)


def shared_path(key):
    path = PREFIX if key == "prefix" else code_path(key)
    info = json.loads((OUTPUT / "lexical-dicts.json").read_text())[str(key)]
    return verify(path, info["sha256"])


def run(p, cap):
    x, n = p.y[0], p.sites
    for name, wire in [
        ("mean", mean_record(p, cap)),
        ("local_vq", best(p, vq_records(p, cap))),
        ("svd", best(p, position_svd(p, cap))),
        ("scalar", best(p, position_svd(p, cap, direct=True))),
    ]:
        write(p.name, name, wire, Payload(wire).used, writer_rrse=rrse(p.y, restore(wire)))
    k = alphabet(n, cap)
    bank = np.load(shared_path(k)).astype(np.float64)
    code = assign(x, bank)
    data = partition.create(0, n, p.d, cap, k, partition.radix(code, k))
    pred = partition.solve(data, **{f"task0_{k}": bank})[0]
    write(
        p.name,
        "radix",
        data,
        partition.HEADER.size + partition.cost(n, k),
        writer_rrse=rrse(x, pred),
        centers=k,
    )
    bank = np.load(shared_path("prefix")).astype(np.float64)
    code, penalty = choose(x, bank, (cap - word_prefix.HEADER.size) * 8)
    data = word_prefix.encode(code, cap)
    pred = word_prefix.solve(data, bank)
    np.testing.assert_array_equal(pred, bank[code])
    write(
        p.name,
        "prefix",
        data,
        word_prefix.HEADER.size + word_prefix.HEADER.unpack_from(data)[-2],
        writer_rrse=rrse(x, pred),
        centers=len(bank),
        penalty=penalty,
    )


if __name__ == "__main__":
    train()
    for b in HELD:
        run(*panel(b))
