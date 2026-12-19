"""Independent per-book audit of the scoring intervention. No text or model calls needed."""

import sys
from itertools import product

import numpy as np

from src.data import RESULTS
from src.lotus import NAMES
from src.velocity_store import check_seals
from src.wisteria import METHODS, WIDTHS

from .common import write
from .guten_data import catalog, require
from .reader_replay import compare, records
from .wisteria_report import DRAWS, SEED

REPORTS = ("lotus_scores", "lotus_comparisons")
EXTRA = (
    "dropped",
    "restored",
    "still_missing",
    "gained",
    "gains_left",
    "added_plain",
    "lost_plain",
    "restored_both",
    "plain_cross",
    "both_cross",
    "plain_strict_loss",
    "plain_only",
)


def read():
    order = [m["book"] for m in catalog()]
    prev = records("wisteria_record")
    now = records("lotus_record")
    for a, b, book in zip(prev, now, order, strict=True):
        require(
            a["book"] == b["book"] == book
            and a["sha256"] == b["sha256"]
            and a["contexts"] == b["contexts"] == "1440"
        )
    count = {
        (i, m, str(k)): np.zeros(len(NAMES) + len(EXTRA) + 1, "i8")
        for i, m, k in product(order, METHODS, WIDTHS)
    }
    for row in records("lotus_counts"):
        v = [int(row[x]) for x in NAMES]
        n = int(row["n"])
        require(set(v) <= {0, 1} and n > 0)
        exact, paper, plain, context, both, one, same, dot = v
        require(dot or (paper == plain and context == both))
        changes = [
            exact * (1 - paper),
            exact * (1 - paper) * plain,
            exact * (1 - paper) * (1 - plain),
            paper * (1 - exact),
            paper * (1 - exact) * plain,
            plain * (1 - paper),
            paper * (1 - plain),
            exact * (1 - paper) * both,
            plain * (1 - one),
            both * (1 - same),
            exact * (1 - plain),
            plain * (1 - exact),
        ]
        count[(row["book"], row["method"], row["width"])] += n * np.array([*v, *changes, 1])
    earlier = records("wisteria_books")
    require(len(earlier) == len(count) == 4800)
    for r, ((i, m, k), vals) in zip(earlier, count.items(), strict=True):
        require(r["book"] == i and r["method"] == m and r["width"] == k and vals[-1] == 30)
        require(
            vals[0] == int(r["strict"])
            and vals[1] == int(r["hit"])
            and vals[len(NAMES)] == int(r["exact_only"])
            and vals[len(NAMES) + 3] == int(r["normalized_only"])
        )
    result = np.stack(list(count.values())).reshape(100, len(METHODS), len(WIDTHS), -1)
    require((result[:, :, :, 7] == result[:, 0, 0, 7][:, None, None]).all())
    return result


def summarize(v):
    draws = (
        np.random.default_rng(SEED).multinomial(100, np.full(100, 0.01), size=DRAWS).astype("f8")
    )
    totals = []
    paired = []
    for j, k in enumerate(WIDTHS + (0,)):
        raw = v[:, :, j, :] if k else v.sum(2)
        n = raw[0, 0, -1] * 100
        for i, m in enumerate(METHODS):
            x = raw[:, i].sum(0)
            r = dict(method=m, width=k, **dict(zip(NAMES + EXTRA + ("n",), x, strict=True)))
            require(
                n == r["n"]
                and r["dropped"] == r["restored"] + r["still_missing"]
                and r["plain"] == r["paper"] + r["added_plain"] - r["lost_plain"]
            )
            totals.append(r)
        for a, b in (
            ("fusion", "without"),
            ("field", "bm25"),
            ("all", "fusion"),
            ("all", "cheap"),
            ("all", "modern"),
        ):
            diffs = raw[:, METHODS.index(a), :7] - raw[:, METHODS.index(b), :7]
            means = 100 * diffs.sum(0) / n
            intervals = np.quantile(draws @ diffs * 100 / n, [0.025, 0.975], axis=0)
            for i, s in enumerate(NAMES[:7]):
                paired.append(
                    dict(
                        first=a,
                        other=b,
                        width=k,
                        n=n,
                        score=s,
                        delta=means[i],
                        lo=intervals[0, i],
                        hi=intervals[1, i],
                    )
                )
    return totals, paired


def main(step):
    check_seals(
        "WISTERIA-RESULTS",
        "WISTERIA-READ",
        "LOTUS-PLAN",
        "LOTUS-CORE",
        "LOTUS-DATA",
        "LOTUS-REPORT",
    )
    if step == "verify":
        check_seals("LOTUS-RESULTS")
    for name, rows in zip(REPORTS, summarize(read()), strict=True):
        if step == "export":
            require(not (RESULTS / (name + ".csv")).exists())
            write(name, rows)
        else:
            require(step == "verify")
            compare(records(name), rows)
        print(name, len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
