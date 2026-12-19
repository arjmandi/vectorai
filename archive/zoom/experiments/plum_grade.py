"""Reconstruct selected substrings, then open the references and group by article."""

import sys
from functools import lru_cache

import numpy as np

from src.pine_data import receipt
from src.plum import BITS, MEASURES, READERS, RULES, TEMPERATURE
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals
from src.yew import SPLITS

from .ash_read import open_collection, population
from .common import score, tokens, write
from .plum_read import file

KEYS = (
    "n",
    "source",
    "exact",
    "f1",
    "supported",
    "changed",
    "better",
    "worse",
    "words",
    "pieces",
    "different",
    "finer_gain",
    "finer_loss",
)


def choose(rows):
    out = []
    for reader in READERS:
        for rule in RULES:
            curve = [
                r
                for r in rows
                if r["reader"] == reader and r["rule"] == rule and int(r["bits"]) == BITS[0]
            ]
            check(tuple(float(r["temperature"]) for r in curve) == TEMPERATURE)
            check(all(r["stage"] == "tune" for r in curve))
            pick = max(curve, key=lambda r: float(r["f1"]))
            out.append(
                {k: pick[k] for k in ("reader", "rule", "temperature", "f1", "exact", "changed")}
            )
    return out


def counts(ix, labels, records):
    result = {k: np.bincount(ix, weights=rec) for k, rec in records.items()}
    for j in range(len(labels)):
        yield dict(article=j, **{k: v[j] for k, v in result.items()})


def grades(stage):
    (log,) = receipt("plum_" + stage + "_reads")
    check(log["stage"] == stage and log["sha256"] == digest(file(stage)))
    with np.load(file(stage)) as s:
        pages, picks, info, bill = s["pages"], s["picks"], s["info"], s["paid"]
    state, docs = open_collection(stage)
    data, query = population(stage)
    n = len(pages)
    check(
        int(log["n"]) == n == len(query)
        and picks.shape == (n, len(READERS), len(TEMPERATURE), len(BITS), len(RULES), 2)
        and info.shape == (*picks.shape[:-2], len(MEASURES))
        and np.isfinite(info).all()
    )
    start = state.work.bank.dp[pages]
    correct = pages == data.labels[query]
    labels, ix = np.unique(data.cluster[query], return_inverse=True)
    check(len(labels) >= 1 and (stage == "pilot" or len(labels) >= 30))
    check(np.all((state.ids == pages[:, None]).sum(1) == 1))

    @lru_cache(maxsize=131072)
    def assess(i, a, b):
        check(0 <= a < b and b - a <= 30)
        lo = state.span[start[i] + a, 0]
        hi = state.span[start[i] + b - 1, 1]
        text = docs[pages[i]][lo:hi].strip()
        check(text)
        exact, f = score(text, data.refs[query[i]])
        return exact, f, len(tokens(text)), lo, hi

    def addresses(pairs):
        return np.array([assess(i, a, b) for i, (a, b) in enumerate(pairs)])

    rows = []
    articles = []
    laws = []
    for r, reader in enumerate(READERS):
        base = addresses(picks[:, r, 0, 0, 0])
        for t, temp in enumerate(TEMPERATURE):
            for d, depth in enumerate(BITS):
                header = dict(stage=stage, reader=reader, temperature=temp, bits=depth)
                measure = info[:, r, t, d]
                check((measure >= 0).all())
                laws.append(
                    dict(
                        **header,
                        n=n,
                        **dict(zip(MEASURES, measure.mean(0), strict=True)),
                        max_tv=measure[:, 0].max(),
                        tied=int((measure[:, -2] > 1).sum()),
                        max_intervals=int(measure[:, -1].max()),
                    )
                )
                for j, rule in enumerate(RULES):
                    pairs = picks[:, r, t, d, j]
                    y = addresses(pairs)
                    high = addresses(picks[:, r, t, 0, j])
                    f = y[:, 1]
                    records = dict(
                        n=np.ones(n),
                        source=correct,
                        exact=y[:, 0],
                        f1=f,
                        supported=f * correct,
                        changed=np.any(y[:, 3:] != base[:, 3:], axis=1),
                        better=f > base[:, 1],
                        worse=f < base[:, 1],
                        words=y[:, 2],
                        pieces=pairs[:, 1] - pairs[:, 0],
                        different=np.any(y[:, 3:] != high[:, 3:], axis=1),
                        finer_gain=high[:, 1] > f,
                        finer_loss=high[:, 1] < f,
                    )
                    check(
                        tuple(records) == KEYS
                        and (j != 0 or not records["changed"].any())
                        and (d != 0 or not records["different"].any())
                    )
                    parts = list(counts(ix, labels, records))
                    for part in parts:
                        articles.append(dict(**header, rule=rule, **part))
                    total = {k: sum(part[k] for part in parts) for k in KEYS}
                    rows.append(
                        dict(
                            **header,
                            rule=rule,
                            articles=len(labels),
                            token_layers=int(bill[:, r, 0].sum()),
                            attention_pairs=int(bill[:, r, 1].sum()),
                            **{k: int(v) if k == "n" else v / n for k, v in total.items()},
                        )
                    )
    return {
        "plum_" + stage + "_scores": rows,
        "plum_" + stage + "_articles": articles,
        "plum_" + stage + "_law": laws,
        **({"plum_choice": choose(rows)} if stage == "tune" else {}),
    }


def main(stage, verify):
    check(stage in (*SPLITS, "pilot"))
    check_seals("PLUM-READ-CODE", "PLUM-GRADE-CODE", "PLUM-" + stage.upper(), "PLUM-CORE")
    if stage == "check":
        check_seals("PLUM-CHOICE")
    for name, rows in grades(stage).items():
        if verify:
            check(receipt(name) == [{k: str(v) for k, v in r.items()} for r in rows])
        else:
            write(name, rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], {"verify": True, "grade": False}[sys.argv[2]])
