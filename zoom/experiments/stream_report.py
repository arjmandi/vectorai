"""Grade raw returns after the timer. Original batched ranks are comparisons only."""

import csv
import sys
from collections import defaultdict

import numpy as np

from src.data import RESULTS
from src.stream_grade import compare, response, rows_for, summary

from .common import write
from .hop_eval import Evidence
from .stream_clock import SPLITS
from .volume_data import full, gold
from .water_live import prepared, reference


def read(name, ints=(), text=()):
    with (RESULTS / f"{name}.csv").open() as f:
        return [
            {k: (int(x) if k in ints else x if k in text else float(x)) for k, x in row.items()}
            for row in csv.DictReader(f)
        ]


def evidence(panel, counts):
    name = f"stream_{panel}"
    outcomes = defaultdict(list)
    compare_to = {"context": "field", "static": "static_field", "bm": "bm"}
    with np.load(RESULTS / f"{name}_responses.npz", allow_pickle=False) as archive:
        for b in SPLITS[panel]:
            meta = Evidence(full(b), gold(b))
            if panel == "long":
                from .shelves_plan import FOLDER

                with np.load(FOLDER / f"orders-{b}.npz", allow_pickle=False) as f:
                    orig = {k: f[k][:, :8] for k in (*compare_to.values(), "trained")}
                if counts[b] != meta.n:
                    raise ValueError("Missing address lists")
                for k, ref in orig.items():
                    if k == "trained":
                        outcomes[b, k].append(
                            np.column_stack((response(meta, ref), np.zeros((meta.n, 2))))
                        )
            else:
                shared, packet, q = prepared(b)
                orig = {}
                for mode in ("context", "static"):
                    u = q["v"] if mode == "context" else shared.table[q["ids"]]
                    orig[compare_to[mode]] = reference(b, shared, packet, q, mode, u)[0]
                from .shelves_read import SOURCE

                with np.load(SOURCE / f"scores-{b}.npz") as f:
                    orig["bm"] = np.argsort(-f["bm"], axis=1, kind="stable")[:, :8]
            for mode, key in compare_to.items():
                reference_ids = orig[key]
                ids = reference_ids.astype(int).copy()
                ids[: counts[b]] = archive[f"{b}_{mode}"]
                metrics = response(meta, ids)[: counts[b]]
                set_change = (np.sort(ids, axis=1) != np.sort(reference_ids, axis=1)).any(axis=1)
                rank_change = (ids != reference_ids).any(axis=1)
                outcomes[b, mode].append(
                    np.column_stack((metrics, set_change[: counts[b]], rank_change[: counts[b]]))
                )
    for (_b, key), arr in list(outcomes.items()):
        outcomes["all", key].extend(arr)
    records = []
    for (b, mode), parts in outcomes.items():
        z = np.vstack(parts)
        any3, complete, fraction, words = z.mean(0)[:4]
        records.append(
            dict(
                book=b,
                input=mode,
                n=len(z),
                any3=any3,
                complete8=complete,
                fraction8=fraction,
                words8=words,
                set_changes=int(z[:, 4].sum()),
                order_changes=int(z[:, 5].sum()),
                saved_control=int(mode == "trained"),
            )
        )
    return records


def main(panel):
    name = f"stream_{panel}"
    counts = {r["book"]: r["n"] for r in read(name + "_index", ("book", "n"))}
    if tuple(counts) != SPLITS[panel]:
        raise ArithmeticError("Unexpected title set")
    clocks = read(
        name + "_live",
        ("book", "index", "trial", "position", "opened", "count", "score_set", "score_order"),
        ("input", "method"),
    )
    stats = summary(rows_for(clocks, counts))
    comparisons = compare(stats, list(counts))
    quality = evidence(panel, counts)
    for x in comparisons:
        print(
            x["input"],
            x["clock"],
            x["method"],
            *(round(x[k], 4) for k in ("ratio", "lower", "upper")),
            flush=True,
        )
    for r in quality:
        if r["book"] == "all":
            print(r, flush=True)
    write(name + "_totals", stats)
    write(name + "_pairs", comparisons)
    write(name + "_quality", quality)


if __name__ == "__main__":
    main(sys.argv[1])
