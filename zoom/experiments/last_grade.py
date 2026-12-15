"""Compare simultaneous availability of all three levels after rank verification."""

import csv
from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.last import CUTS
from src.last_grade import limits, metrics, pairs
from src.vertex_data import RESULTS, titles
from src.vertex_study import verify

from .common import write
from .hop_eval import Evidence
from .last_read import CASES, LAYOUT, PLACE, TARGETS
from .volume_data import full, gold


def verify_files():
    for name in ("LAST", "LAST-PRICES", "LAST-PROGRAM", "LAST-READ", "VERTICES-TEST-READ"):
        verify(name + ".sha256")
    with (RESULTS / "last_ranks.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [(int(r["book"]), r["target"]) for r in rows] != [
        (b, key) for b in titles("test") for key in TARGETS
    ]:
        raise ValueError("Incomplete panel")
    for r in rows:
        path = PLACE / (r["target"] + "-" + r["book"] + ".npz")
        if digest(path) != r["sha256"]:
            raise ValueError("Check ranking")
    return rows


def stack(parts):
    return [
        {key: np.concatenate([p[u][key] for p in parts]) for key in parts[0][u]}
        for u in range(len(CUTS))
    ]


def read(target, rows):
    inputs = defaultdict(list)
    books = []
    sizes = []
    spans = []
    levels = []
    for row in rows:
        if row["target"] != target:
            continue
        b = int(row["book"])
        n = int(row["n"])
        meta = Evidence(full(b), gold(b))
        if meta.n != n:
            raise ValueError("Different number of questions")
        with np.load(PLACE / f"{target}-{b}.npz", allow_pickle=False) as f:
            tab = {key: f[key] for key in f.files}
        if set(tab) != set(LAYOUT) or any(tab[k].shape != (n, *s) for k, s in LAYOUT.items()):
            raise ValueError("Wrong trace")
        for j, case in enumerate(CASES):
            inputs[case].append(metrics(tab, meta, j))
        books.append(np.full(n, b))
        sizes.append(np.full(n, int(row["groups"])))
        spans.append(np.full(n, int(row["positions"])))
        levels.append(meta.hops)
    return (
        {key: stack(parts) for key, parts in inputs.items()},
        np.concatenate(books),
        np.concatenate(sizes),
        np.concatenate(spans),
        np.concatenate(levels),
    )


def main():
    rows = verify_files()
    intervals = []
    tables = []
    borders = []
    for name in TARGETS:
        panel, b, sizes, spans, hops = read(name, rows)
        if len(hops) != 1953:
            raise ValueError("Incomplete test")
        if name == "rate12":
            intervals = pairs(b, panel[0.05, "live"], panel[0.05, "factor"])
        groups = [("all", np.ones(len(b), bool)), ("four", hops == 4), ("drop37", b != 37)]
        groups.extend([(str(k), b == k) for k in np.unique(b)])
        for (alpha, rule), results in panel.items():
            for k, raw in zip(CUTS, results, strict=True):
                key = dict(target=name, alpha=alpha, rule=rule, k=k)
                borders.append(
                    dict(**key, **limits(raw["min_open"], raw["exact"], sizes, raw["opened"], k))
                )
                for subset, sel in groups:
                    n = int(sel.sum())
                    if not n:
                        continue
                    fields = {field: values[sel].mean() for field, values in raw.items()}
                    q = np.quantile(raw["opened"][sel], (0.5, 0.9, 0.95, 1))
                    tables.append(
                        dict(
                            **key,
                            subset=subset,
                            n=n,
                            **fields,
                            median=q[0],
                            p90=q[1],
                            p95=q[2],
                            max_depth=q[3],
                            share=raw["opened"][sel].sum() / sizes[sel].sum(),
                            token_share=raw["positions"][sel].sum() / spans[sel].sum(),
                        )
                    )
                if alpha == 0.05:
                    print(
                        name,
                        rule,
                        k,
                        round(raw["joint"].mean(), 4),
                        round(raw["exact"].mean(), 4),
                        round(raw["opened"].mean(), 2),
                        round(borders[-1]["mixture_ratio"], 3),
                        flush=True,
                    )
    write("last_results", tables)
    write("last_limits", borders)
    write("last_pairs", intervals)
    print("verified", len(tables), len(borders), len(intervals), flush=True)


if __name__ == "__main__":
    main()
