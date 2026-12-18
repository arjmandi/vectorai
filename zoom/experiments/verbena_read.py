"""Replay each committed physical alternative as a separately paid observation."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.guten import check
from src.native import extension
from src.poppy_store import COUNT, PER, graph, inventory
from src.tulip import save
from src.velocity_store import check_seals
from src.verbena import CAP
from src.verbena_order import NAMES, PRICE, READERS, SHUFFLE, TARGETS, Design, Menu, replay

from .common import tokens, write
from .freesia_read import restore as combined
from .guten_data import catalog
from .magnolia_inputs import tokenizer
from .poppy_read import restore as development
from .rooted_data import tab

HOME = CACHE / "verbena"
DETAIL = ("nodes", "physical", "clipped", "repeat", "duplicate", "multi", "max_input", "max_reply")


def path(book, kind="choices"):
    return HOME / (str(book) + "-" + kind + ".npz")


def bundles(split):
    check_seals(
        "VERBENA-PLAN",
        "VERBENA-ORDER-PLAN",
        "VERBENA-CORE",
        "VERBENA-EXHAUST",
        "VERBENA-ORDER-CODE",
        "VERBENA-READ-CODE",
        "POPPY-STORE-CODE",
        "POPPY-READ-CODE",
        "FREESIA-DEVICE",
        "FREESIA-READ-CODE",
        "GUTEN-DATA",
    )
    if split == "val":
        check_seals("POPPY-VAL-READ")
        restore = development
        cited = tab("poppy_val_reads")
    else:
        check(split == "test")
        check_seals("FREESIA-COMBINED")
        restore = combined
        cited = tab("freesia_combined_reads")
    t = tokenizer()
    for seq, (m, r, a) in enumerate(zip(catalog(split), inventory(split), cited, strict=True)):
        check(a["sha"] == r["source"] and a["book"] == m["book"] == r["book"])
        bank = restore(m, a)
        layout, names, _, _ = graph(r, False)
        ids = [bank["names"].tolist().index(k) for k in names]
        lookup = bank["lookup"][:, ids]
        check(lookup.shape == (PER, COUNT, 3))
        # Restore the historical outputs once for replay. A controller sees no array of answers.
        normalized = [
            tuple(tokens(t.decode(seq[:n].tolist(), skip_special_tokens=True)))
            for seq, n in zip(bank["answers"], bank["outlen"], strict=True)
        ]
        check(len(normalized) == len(bank["question"]))
        data = []
        calls = inputs = outputs = 0
        for i, link in enumerate(layout.links()):
            case = query(layout.sizes[i], layout.index[i], link, lookup[i], bank["inlen"])
            menus, original = case
            check(all(bank["question"][j] == i for j in original))
            rows = [normalized[j] for j in original]
            lengths = [int(bank["outlen"][j]) for j in original]
            data.append((menus, rows, lengths))
            paid = set(original) | {int(bank["lookup"][i, -1, 0])}
            calls += len(paid)
            inputs += sum(int(bank["inlen"][j]) for j in paid)
            outputs += sum(int(bank["outlen"][j]) for j in paid)
        check(
            (calls, inputs, outputs) == tuple(int(r[k]) for k in ("physical", "inputs", "outputs"))
        )
        yield seq, r, data


def query(sizes, index, link, mapping, input_cost):
    inventory = {}
    ids = []
    weight = []
    for h, v in enumerate(sizes):
        native = np.full(v, -1, "i")
        native[index[:, h]] = mapping[:, h]
        check((native >= 0).all() and np.array_equal(native[index[:, h]], mapping[:, h]))
        ids.append(tuple(inventory.setdefault(int(j), len(inventory)) for j in native))
        weight.append(tuple(np.bincount(index[:, h], minlength=v).tolist()))
    lengths = tuple(int(input_cost[i]) for i in inventory)
    edges = tuple(e.tolist() for e in link)
    equal = tuple(tuple(1 for _ in row) for row in weight)
    return tuple(
        Menu(tuple(ids), edges, tuple(w), lengths).verify() for w in (weight, equal)
    ), tuple(inventory)


def stats(case):
    menus, rows, out = case
    m = menus[0]
    own = m.owners()
    return (
        sum(map(len, m.ids)),
        len(rows),
        sum(len(a) > CAP for a in rows),
        sum(len(a) > len(set(a)) for a in rows),
        sum(len(r) > 1 for r in own),
        sum(len({h for h, _ in r}) > 1 for r in own),
        max(m.inputs),
        max(out),
    )


def measure(seq, book):
    pick = np.empty((PER, len(TARGETS), len(READERS), 3), "i2")
    cost = np.empty((PER, len(TARGETS), len(NAMES), len(PRICE)), "i")
    elapsed = np.zeros(len(TARGETS))
    details = []
    for i, case in enumerate(book):
        details.append(stats(case))
        menus, answers, outlen = case
        for j, m in enumerate(menus):
            t = clock()
            d = Design.make(m, SHUFFLE + seq * PER + i)
            records, full = replay(d, answers, outlen)
            elapsed[j] += clock() - t
            cost[i, j] = [r.costs for r in records]
            pick[i, j] = full
        check(np.array_equal(cost[i, 0, -1], cost[i, 1, -1]))
    return dict(pick=pick, cost=cost, details=np.asarray(details, "i")), elapsed


def summarize(split, r, packed, target, method):
    j = TARGETS.index(target)
    k = NAMES.index(method)
    s = packed["cost"][:, j, k, :]
    u = packed["pick"][:, j]
    d = packed["details"]
    base = packed["cost"][:, j, -1, :]
    check((s[:, :3] <= base[:, :3]).all() and np.array_equal(d[:, 1], base[:, 0]))
    check(s.shape == (PER, len(PRICE)))
    return dict(
        split=split,
        book=r["book"],
        target=target,
        method=method,
        questions=PER,
        **dict(zip(PRICE, s.sum(0), strict=True)),
        **{
            v: (d[:, z].max() if v.startswith("max_") else d[:, z].sum())
            for z, v in enumerate(DETAIL)
        },
        skipped=int((s[:, 0] < base[:, 0]).sum()),
        halved=int((2 * s[:, 0] <= base[:, 0]).sum()),
        different_cut=int((u[:, 0] != u[:, 1]).any(1).sum()),
        different_majority=int((u[:, 0] != u[:, 2]).any(1).sum()),
    )


def run(split, mode):
    check(mode in ("export", "verify"))
    HOME.mkdir(exist_ok=True)
    extension("verbena")
    work = []
    files = []
    prior = (
        {} if mode == "export" else {row["book"]: row for row in tab("verbena_" + split + "_files")}
    )
    for seq, r, b in bundles(split):
        packed, t = measure(seq, b)
        name = r["book"]
        f = path(name)
        if mode == "verify":
            check(f.exists())
        key = save(f, packed)
        for target in TARGETS:
            work.extend(summarize(split, r, packed, target, k) for k in NAMES)
        row = dict(
            split=split,
            book=name,
            features=r["sha"],
            source=r["source"],
            sha=key,
            bytes=f.stat().st_size,
            policy=t[0],
            display=t[1],
        )
        if prior:
            for field in ("policy", "display"):
                row[field] = prior[name][field]
            check({k: str(v) for k, v in row.items()} == prior[name])
        files.append(row)
        print(
            split,
            mode,
            seq + 1,
            name,
            len(b),
            int(packed["details"][:, 1].sum()),
            round(t.sum(), 3),
            flush=True,
        )
    for k, data in (("cost", work), ("files", files)):
        target = "verbena_" + split + "_" + k
        if mode == "export":
            write(target, data)
        check(tab(target) == [{k: str(v) for k, v in row.items()} for row in data])
    print("verified", split, mode, len(work), len(files))


if __name__ == "__main__":
    run(*sys.argv[1:])
