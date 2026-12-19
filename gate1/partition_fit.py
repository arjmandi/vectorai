"""Train public dictionaries without access to the target texts. Encode from states alone."""

import argparse

import numpy as np
from budget import cap_for
from common import CACHE, OUTPUT, TASKS, digest, save_json
from fit import log_path, record_path
from hidden import READER, trajectory_path
from interpreter import decode
from partition import HEADER, cost, create, radix
from record import packed_bytes
from static import assign, kmeans

BANK = CACHE / "partitions.npz"


def table(x, k):
    def fit(seed):
        y, _, _ = kmeans(x, k, seed, iterations=50)
        half = y.astype("<f2")
        error = np.sum((x - half[assign(x, half.astype(float))]) ** 2)
        return error, half

    return min((fit(seed) for seed in (87, 1894, 7073, 951)), key=lambda t: t[0])[1]


def prepare_bank():
    decoder = np.load(READER)
    bank = {}
    for task in TASKS:
        z = np.load(trajectory_path(task, "train"))
        for k in range(20, 29):
            bank[f"task{task}_{k}"] = table(z, k)
        if task != 5:
            continue
        facts = decode(z, decoder)
        transfers = sorted({f for f in facts if f.verb == "give"})
        assert len(transfers) == 36
        groups = [np.array([f == tr for f in facts]) for tr in transfers]
        book = np.stack([z[ids].mean(axis=0) for ids in groups]).astype("<f2")
        assert decode(book.astype(float), decoder) == transfers
        bank["transfers"] = book
        other = z[[f.verb != "give" for f in facts]]
        for k in range(2, 17):
            bank[f"others_{k}"] = table(other, k)
    np.savez(BANK, **bank)
    save_json(
        OUTPUT / "partition-shared.json",
        {
            "sha256": digest(BANK),
            "bytes": BANK.stat().st_size,
            "arrays": {name: a.nbytes for name, a in bank.items()},
        },
    )


def encode(z, task, cap, bank, priority=False):
    n, d = z.shape
    if not priority:
        k = max(k for k in range(2, 65) if HEADER.size + cost(n, k) <= cap)
        name = f"task{task}_{k}"
        codes = assign(z, bank[name].astype(float))
        return create(task, n, d, cap, k, radix(codes, k)), [name]
    if task != 5:
        raise ValueError("Transfer variant for task 5 only")
    reader = np.load(READER)
    facts = decode(z, reader)
    mask = np.array([f.verb == "give" for f in facts])
    tr = bank["transfers"].astype(float)
    names = decode(tr, reader)
    count = int(mask.sum())
    k = len(tr)
    codes = np.array([names.index(f) for f in facts if f.verb == "give"])
    remain = cap - HEADER.size - packed_bytes(n, 1) - cost(count, k)
    k2 = max(k2 for k2 in range(2, 65) if cost(n - count, k2) <= remain)
    name = f"others_{k2}"
    remainder = assign(z[~mask], bank[name].astype(float))
    body = radix(codes, k) + radix(remainder, k2)
    return create(task, n, d, cap, k, body, mask=mask, k2=k2), ["transfers", name]


def fit():
    with np.load(BANK) as bank:
        for task in TASKS:
            z = np.load(trajectory_path(task, "test"))
            cap = cap_for(task, 2)
            name = f"task-{task}-test"
            for method in ["radix", "priority"] if task == 5 else ["radix"]:
                wire, tables = encode(z, task, cap, bank, method == "priority")
                assert len(wire) == cap
                path = record_path(name, cap, method)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(wire)
                header = HEADER.unpack_from(wire)
                used = HEADER.size + header[-2]
                save_json(
                    log_path(name, cap, method),
                    {
                        "panel": name,
                        "method": method,
                        "cap": cap,
                        "used": used,
                        "tables": tables,
                        "sha256": digest(path),
                        "table_bytes": sum(bank[k].nbytes for k in tables),
                    },
                )
                print(name, method, used, cap, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    args = p.parse_args()
    if args.fit:
        fit()
    else:
        prepare_bank()
