"""Charge the complete query before and after accelerating the event solver's inputs."""

import resource
import sys
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.wordfield import Library, engine

from .common import write
from .relic_data import books, gold, questions

METHODS = ["dense", "radius", "adaptive", "lexical", "events_only"]


def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def run(archive, limit=10000, block=64):
    names = books()
    prompts = questions()
    labels = gold()
    inv = pd.read_csv(RESULTS / "relic_inventory.csv")
    machine = engine()
    if archive:
        rows = inv[inv.tag == "extra"].iloc[:limit]
        assert len(rows) == limit and rows.digest.nunique() == limit
        all_titles = sorted(inv[inv.tag == "extra"].book.unique())
        assert len(all_titles) == 51
        groups = [("collection", rows.row.to_numpy(), all_titles)]
        name = "indexed_10k" if limit == 10000 else f"indexed_pilot{limit}"
        repeats = 1
    else:
        groups = [(t, u.row.to_numpy(), [t]) for t, u in inv[inv.tag == "test"].groupby("book")]
        name = "indexed_books"
        repeats = 9
    rng = np.random.default_rng(550)
    setup = []
    timing = []
    records = {s: [] for s in METHODS}
    order = []
    decoded = {s: [] for s in METHODS}
    events = {s: [] for s in METHODS}
    # Each query gets freshly processed in every timed arm, including normalization.
    source_count = 0
    for label, idx, titles in groups:
        t0 = time.perf_counter()
        library = Library({t: names[t] for t in titles}, machine)
        built = time.perf_counter() - t0
        source_count += len(titles)
        setup.append(
            dict(
                collection=label,
                books=len(titles),
                requests=len(idx),
                sentences=library.bounds[-1],
                grams=library.table.terms,
                setup_s=built,
                rss=memory(),
            )
        )
        print("loaded", setup[-1], flush=True)
        for method in METHODS:
            library.search(
                [("A warm up request about breakfast.", "Another point of view.")], mode=method
            )
        # Interleave blocks to reduce order/thermal effects. Results of the
        # first pass are scored after all methods finish their timed calls.
        for begin in range(0, len(idx), block):
            b = idx[begin : begin + block]
            q = [(prompts[i]["before"], prompts[i]["after"]) for i in b]
            order.extend(b)
            for rep in range(repeats):
                for slot, op in enumerate(rng.permutation(METHODS)):
                    start = time.perf_counter_ns()
                    out, pos, z, work = library.search(q, k=8, width=5, mode=op)
                    elapsed = time.perf_counter_ns() - start
                    timing.append(
                        dict(
                            collection=label,
                            block=begin,
                            order=slot,
                            repeat=rep,
                            n=len(b),
                            method=op,
                            seconds=elapsed * 1.0e-9,
                        )
                    )
                    if not rep:
                        records[op].append(pos)
                        events[op].append(work)
                        for i, candidates in zip(b, out, strict=True):
                            if not candidates:
                                decoded[op].append((0.0,) * 7)
                                continue
                            sentence = labels[i]["start"]
                            length = labels[i]["length"]
                            target = prompts[i]["novel"]
                            same = np.array([v.book == target for v in candidates])
                            hit = (
                                np.array(
                                    [
                                        v.first <= sentence and sentence + length <= v.stop
                                        for v in candidates
                                    ]
                                )
                                & same
                            )
                            original = [
                                v.quote == " ".join(names[v.book][v.first : v.stop])
                                for v in candidates
                            ]
                            assert all(original)
                            decoded[op].append(
                                (
                                    same[0],
                                    same.any(),
                                    hit[0],
                                    hit.any(),
                                    len(candidates),
                                    len(candidates[0].quote.split()),
                                    sum(len(v.quote.split()) for v in candidates),
                                )
                            )
            if begin % 1024 == 0:
                print(label, begin, round(time.perf_counter() - t0, 2), flush=True)
        del library
    rows = []
    meta = pd.DataFrame(timing)
    alltimes = meta.groupby(["collection", "block", "method"]).seconds.median().unstack()
    baseline = np.concatenate(records["dense"])
    count = len(order)
    setup_time = sum(row["setup_s"] for row in setup)
    rate = alltimes.sum(0)
    pairs = []
    for op in METHODS:
        v = np.asarray(decoded[op], dtype=float)
        work = np.concatenate(events[op])
        pos = np.concatenate(records[op])
        mismatches = int((pos != baseline).any(1).sum())
        rows.append(
            dict(
                method=op,
                n=count,
                books=source_count,
                seconds=rate[op],
                mean_ms=rate[op] * 1000 / count,
                setup_s=setup_time,
                total_s=setup_time + rate[op],
                dense_ratio=(setup_time + rate["dense"]) / (setup_time + rate[op]),
                radius_ratio=(setup_time + rate["radius"]) / (setup_time + rate[op]),
                service_ratio=rate["dense"] / rate[op],
                events=work[:, 0].mean(),
                visits=work[:, 1].mean(),
                different=mismatches,
                **dict(
                    zip(
                        ["book1", "book8", "full1", "full8", "returned", "words1", "words8"],
                        v.mean(0),
                        strict=True,
                    )
                ),
            )
        )
        print(name, rows[-1], flush=True)
        if op != "adaptive":
            x = alltimes[op].values
            y = alltimes["adaptive"].values
            rng1 = np.random.default_rng(485)
            cases = rng1.integers(len(x), size=(4000, len(x)))
            a = x[cases].sum(1)
            b = y[cases].sum(1)
            for phase, t in [("service", 0.0), ("total", setup_time)]:
                lo, hi = np.quantile((a + t) / (b + t), [0.025, 0.975])
                pairs.append(
                    dict(
                        method="adaptive",
                        control=op,
                        cost=phase,
                        ratio=(x.sum() + t) / (y.sum() + t),
                        lo=lo,
                        hi=hi,
                    )
                )
    write(name + "_phases", setup)
    write(name + "_blocks", timing)
    write(name + "_ratios", pairs)
    write(name, rows)
    np.savez_compressed(
        RESULTS / (name + ".npz"), rows=order, **{op: np.concatenate(records[op]) for op in METHODS}
    )
    if not archive:
        old = np.load(RESULTS / "wave_k8.npz")
        audit = []
        for method in ["dense", "radius", "adaptive", "events_only"]:
            ref = old[method][order]
            fresh = np.concatenate(records[method])
            audit.append(
                dict(
                    method=method,
                    n=count,
                    changed=int(np.any(ref != fresh, 1).sum()),
                    first=int((ref[:, 0] != fresh[:, 0]).sum()),
                )
            )
        write("indexed_parity", audit)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "books":
            run(False)
        elif job == "test":
            run(True)
        elif job == "pilot":
            run(True, 96)
        else:
            raise ValueError(job)
