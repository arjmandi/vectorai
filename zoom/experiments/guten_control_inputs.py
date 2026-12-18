"""Independent shortlists. Original positions are used to verify equality only after selection."""

import csv
import hashlib
import sys
from time import perf_counter as clock

import numpy as np

from src.guten import Shelf
from src.guten_controls import ARMS, BANDWIDTHS, arguments, common, distance, positional, shortlist
from src.guten_terms import Dictionary
from src.native import extension
from src.velocity_store import check_seals

from .guten_audit import OUT, save
from .guten_capture import METHODS
from .guten_capture import load as archived
from .guten_data import ROOT, catalog, inputs, require
from .guten_encode import load as encoding
from .guten_field import load as field

PATH = ROOT.parent / "guten_controls"
KEYS = ("ids", "parent", "full", "fusion")
LIST = "guten_controls_inputs"


def digest(data):
    h = hashlib.sha256()
    for k in sorted(data):
        x = data[k]
        require(x.dtype.kind in "bifu" and np.isfinite(x).all())
        h.update(repr((k, x.shape, x.dtype.str)).encode("ascii") + b"\n")
        h.update(x.tobytes())
    return h.hexdigest()


def read_csv(key):
    with (OUT / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def stored(b, key):
    with np.load(PATH / f"plan_{b}.npz", allow_pickle=False) as z:
        a = dict(z)
    require(set(a) == set(KEYS) and digest(a) == key)
    return a


def per_book(meta):
    b = int(meta["book"])
    start = clock()
    book = inputs(meta)
    geo, terms = field(meta)
    emb, vectors = encoding(meta)
    loaded = clock()
    s = Shelf.build(book.chunks)
    d = Dictionary.build(s)
    args = arguments(d, book.questions)
    setup = clock()
    base = common(s, terms["bm25"], terms["small"], vectors)
    main = clock()
    # Four-signal choices are frozen before either proximity calculation.
    four = shortlist(s, base)
    plain = clock()
    a, peak, add, locus = [
        np.stack(v) for v in zip(*(distance(d, q) for q in book.questions), strict=True)
    ]
    closed = clock()
    require(np.array_equal(peak, terms["peak"]) and np.array_equal(locus, terms["locus"]))
    discrepancy = max(float(abs(x - terms[k]).max()) for k, x in (("word", a), ("alone", add)))
    require(discrepancy < 1e-12)
    original = shortlist(s, base, terms["word"])
    direct = shortlist(s, base, a)
    plus = shortlist(s, base, add)
    for k in KEYS:
        require(np.array_equal(direct[k], original[k]), f"Identity failure {b} {k}")
    check = clock()
    policies = [original, four, plus]
    times = {}
    for w in BANDWIDTHS:
        t = clock()
        policies.append(shortlist(s, base, positional(args, w)))
        times[f"plm_{w}_s"] = clock() - t
    require(len(policies) == len(ARMS))
    data = {k: np.stack([r[k] for r in policies]) for k in KEYS}
    receipt = digest(data)
    # No previously evaluated list can enter the search above.
    history, prior = archived(meta)
    for k in KEYS:
        require(np.array_equal(original[k], prior[k]))
    require(np.array_equal(four["full"], prior["ranks"][:, METHODS.index("without")]))
    require(
        geo["book"]["sha"] == history["book"]["field"] and emb["sha"] == history["book"]["vector"]
    )
    for q in range(30):
        for row in policies:
            require(set(row["full"][q]) <= set(row["parent"][q]))
            require(len(set(row["ids"][q])) == 32 and len(set(row["full"][q])) == 20)
    details = []
    for arm, choice in zip(ARMS, policies, strict=True):
        info = {}
        for tag in ("full", "ids"):
            changed = [
                len(set(v) - set(x)) for v, x in zip(choice[tag], original[tag], strict=True)
            ]
            info[f"{tag}_changed"] = sum(bool(j) for j in changed)
            info[f"{tag}_new"] = sum(changed)
        details.append(
            dict(
                book=b,
                arm=arm,
                top_changed=int(np.sum(choice["full"][:, 0] != original["full"][:, 0])),
                **info,
            )
        )
    stats = dict(
        book=b,
        n=len(book.questions),
        regions=a.size,
        words=s.n,
        comparisons=a.size * 2,
        max_error=discrepancy,
        assigned=receipt,
    )
    cost = dict(
        book=b,
        load_s=loaded - start,
        terms_s=setup - loaded,
        shared_s=main - setup,
        baseline_s=plain - main,
        identity_s=closed - plain,
        checks_s=check - closed,
        **times,
        elapsed_s=clock() - start,
    )
    return data, stats, details, cost


def run(mode):
    require(mode in ("export", "verify"))
    check_seals(
        "GUTEN-CONTROLS-PLAN",
        "GUTEN-AUDIT-PLAN",
        "GUTEN-DATA",
        "GUTEN-OBSERVATIONS",
        "GUTEN-FIELD",
        "GUTEN-RANKER",
        "GUTEN-PEAKS",
        "GUTEN-BGE",
    )
    extension("guten_plm")
    PATH.mkdir(exist_ok=True)
    table, log, costs = [], [], []
    for i, meta in enumerate(catalog()):
        b = int(meta["book"])
        part, row, detail, record = per_book(meta)
        p = PATH / f"plan_{b}.npz"
        if mode == "export" and not p.exists():
            temp = p.with_suffix(".pending")
            with temp.open("wb") as file:
                np.savez_compressed(file, **part)
            temp.replace(p)
        restored = stored(b, row["assigned"])
        require(all(np.array_equal(restored[k], x) for k, x in part.items()))
        log.extend(detail)
        table.append(row)
        costs.append(record)
        print(
            mode,
            i + 1,
            b,
            row["regions"],
            row["max_error"],
            round(record["elapsed_s"], 3),
            flush=True,
        )
    require(len(table) == 100 and sum(r["regions"] for r in table) == 4323000)
    save(LIST, table, mode)
    save("guten_controls_changes", log, mode)
    if mode == "export" and not (OUT / "guten_controls_clock.csv").exists():
        save("guten_controls_clock", costs, mode)


if __name__ == "__main__":
    run(sys.argv[1])
