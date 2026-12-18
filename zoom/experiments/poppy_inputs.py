"""Observe only text, previous displays and generated responses while writing numeric features."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_display import MENUS as OLD
from src.freesia import displays
from src.freesia_book import PRIMARY
from src.guten import Shelf, check
from src.magnolia_display import MENUS as NEW
from src.poppy_features import features
from src.poppy_store import COUNT, HOME, PER, SPLITS, Layout, address, graph
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .freesia_read import records as old_records
from .freesia_read import restore as old_restore
from .guten_data import catalog, inputs
from .magnolia_inputs import tokenizer
from .peony_source import inputs_for
from .poppy_read import records, restore
from .rooted_data import tab

REGISTERED = tuple("azalea." + k for k in OLD) + tuple("magnolia." + k for k in NEW)


def get(split, m, j, r, t):
    b = inputs(m)
    shelf = Shelf.build(b.chunks)
    if split == "val":
        groups = records(m, j)
        bank = restore(m, r)
    else:
        check(split == "test")
        groups, primary = old_records(m, "combined", j)
        check(primary == PRIMARY)
        bank = old_restore(m, r)
    names, runs = displays(groups, PRIMARY)
    check(bank["names"].tolist() == list(names))
    ids = np.array([names.index(k) for k in REGISTERED], "i")
    check(len(ids) == COUNT and (np.diff(ids) > 0).all() and names[-1] == "blank")
    selected = REGISTERED.index(PRIMARY)
    decoded = [
        t.decode(row[:n].tolist(), skip_special_tokens=True)
        for row, n in zip(bank["answers"], bank["outlen"], strict=True)
    ]
    check(len(decoded) == int(r["distinct"]))
    cases = []
    blanks = []
    rate = dict(physical=0, logical=0, inputs=0, outputs=0, blank_calls=0)
    for i, q in enumerate(b.questions):
        case = inputs_for(i, q, runs[i], names, bank, shelf, decoded, ids, selected)
        blank = bank["lookup"][i, -1]
        check((blank[0] == blank).all() and bank["question"][blank[0]] == i)
        paid = np.unique(np.concatenate([*case.identity, blank[:1]]))
        check((bank["question"][paid] == i).all())
        rate["logical"] += COUNT * 3 + 1
        rate["physical"] += len(paid)
        rate["inputs"] += int(bank["inlen"][paid].sum())
        rate["outputs"] += int(bank["outlen"][paid].sum())
        rate["blank_calls"] += int(
            all(blank[0] not in ids_at_width for ids_at_width in case.identity)
        )
        cases.append(case)
        blanks.append(decoded[blank[0]])
    check(len(cases) == PER and rate["physical"] <= len(decoded))
    return cases, blanks, rate


def bundle(split):
    check_seals(
        "POPPY-PLAN",
        "POPPY-FIELD-PLAN",
        "POPPY-READ-CODE",
        "POPPY-INPUT-CODE",
        "POPPY-FIELD-CODE",
        "POPPY-STORE-CODE",
        "POPPY-FEATURE-CODE",
        "PEONY-CORE",
        "PEONY-SOURCE-CODE",
        "FREESIA-READ-CODE",
        "FREESIA-DEVICE",
        "AZALEA-" + split.upper() + "-DISPLAYS",
        "MAGNOLIA-" + split.upper() + "-DISPLAYS",
        "GUTEN-DATA",
    )
    if split == "val":
        check_seals("POPPY-VAL-READ")
        readings = tab("poppy_val_reads")
    else:
        check(split == "test")
        check_seals("FREESIA-COMBINED")
        readings = tab("freesia_combined_reads")
    t = tokenizer()
    for j, (m, r) in enumerate(zip(catalog(split), readings, strict=True)):
        start = clock()
        check(m["book"] == r["book"] and m["split"] == split)
        cases, blank, rate = get(split, m, j, r, t)
        yield m, r, cases, blank, rate, clock() - start


def pack(cases, blanks):
    pieces = []
    fields = None
    for case, blank in zip(cases, blanks, strict=True):
        names, x = features(case, REGISTERED, blank)
        if fields is None:
            fields = names
        check(fields == names)
        pieces.append(x)
    dims = np.array([c.graph.widths for c in cases], "i2")
    picks = np.stack([c.graph.index for c in cases]).astype("i2")
    bits = np.concatenate([e.ravel() for c in cases for e in c.graph.edges])
    layout = Layout(dims, picks, bits).verify()
    check(
        all(
            np.array_equal(e, c.graph.edges[j])
            for c, pair in zip(cases, layout.links(), strict=True)
            for j, e in enumerate(pair)
        )
    )
    return dict(
        policies=np.asarray(REGISTERED),
        fields=np.asarray(fields),
        values=np.vstack(pieces),
        sizes=dims,
        index=picks,
        bits=bits,
    )


def main(split):
    HOME.mkdir(exist_ok=True)
    records = []
    initial = clock()
    for m, source, cases, blanks, charges, load in bundle(split):
        start = clock()
        book = m["book"]
        dataset = pack(cases, blanks)
        elapsed = clock() - start
        f = address(book, "features")
        sha = save(f, dataset)
        row = dict(
            split=split,
            book=book,
            input=m["input"],
            source=source["sha"],
            questions=PER,
            policies=COUNT,
            nodes=len(dataset["values"]),
            features=len(dataset["fields"]),
            links=int(dataset["bits"].sum()),
            **charges,
            load=load,
            build=elapsed,
            storage=clock() - start - elapsed,
            bytes=f.stat().st_size,
            sha=sha,
        )
        a, names, fields, x = graph(row)
        check(
            names == REGISTERED
            and np.array_equal(x, dataset["values"])
            and len(fields) == x.shape[1]
        )
        records.append(row)
        print(
            split,
            len(records),
            book,
            row["nodes"],
            row["features"],
            row["physical"],
            round(clock() - initial, 2),
            flush=True,
        )
    check(len(records) == SPLITS[split])
    write("poppy_" + split + "_features", records)
    print("verified", split, len(records), sum(r["nodes"] for r in records))


if __name__ == "__main__":
    main(sys.argv[1])
