"""Two nested sensitivity calculations. Re-optimize each empirical frontier on every draw."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.frontier import upper
from src.nano_order import NAMES

from .common import write
from .forum_eval import TAG_A, store
from .forum_index import NAMES as TASKS
from .forum_index import TEST

DRAWS = 5000
PRIMARY_A = ("fixed_calls", "withheld", "one")
PRIMARY_B = ("fixed_tokens", "simple", "full_16")


def contrasts(study):
    if study == "a":
        other = [
            "fixed_calls",
            "fixed_tokens",
            "both_calls",
            "both_tokens",
            "local_calls",
            "local_tokens",
            "withheld",
            "one",
            "original",
            "initial",
            "margin",
            "maximum",
            "posterior",
            "law",
            "adaptive_permuted",
            "full_8",
            "full_16",
            "full_32",
            "full_0",
        ]
        return {
            "adaptive": other,
            "one": ["fixed_calls", "fixed_tokens", "one_permuted", "full_8", "full_16", "full_32"],
            "posterior": ["both_calls", "law", "fixed_calls", "adaptive"],
            "withheld": ["fixed_calls", "full_8", "one"],
        }
    both = [
        "fixed_tokens",
        "fixed_calls",
        "local_tokens",
        "full_only_tokens",
        "simple",
        "constant",
        "maximum",
        "margin",
        "full_0",
        "full_8",
        "full_16",
        "full_32",
        "title_8",
        "title_16",
        "title_32",
        "transfer",
        "direct",
        "oracle",
        "best_oracle",
    ]
    return {
        "all": both,
        "transfer": [
            "matched",
            "blind",
            "blend",
            "direct",
            "fixed_tokens",
            "full_16",
            "oracle",
            "simple",
        ],
        "simple": ["fixed_tokens", "full_16", "local_tokens"],
        "best_oracle": ["full_16", "full_32", "fixed_tokens"],
    }


def groups(study, keys, m):
    ref = np.arange(m)
    if study == "a":
        full = ref[:33]
        assert [keys[j] for j in full] == [f"full_{w}" for w in range(33)]
        return dict(fixed=full, both=ref)
    return dict(fixed=ref, full_only=np.array([i for i in ref if keys[i].startswith("full_")]))


def bills(rows, study, keys, m, local=False):
    """Separate score and quota axes. Price every frontier in each matching unit."""
    y, c, w = rows
    offers = {}
    for family, ix in groups(study, keys, m).items():
        if local and family != "fixed":
            continue
        for unit, charge in (("calls", c), ("tokens", w)):
            label = ("local" if local else family) + "_" + unit
            quotes = upper(charge[:, ix], y[:, ix], charge[:, m:])
            offers[label] = quotes.value
    return offers


def samples(x, study, keys, m, rng, count):
    n = len(x[0])
    draws = [np.empty((1 + count, a.shape[1])) for a in x]
    for v, a in zip(draws, x, strict=True):
        v[0] = a.mean(0)
    # Reuse an identical list of question indices for every method, metric and cost.
    for j in range(1, 1 + count, 250):
        upto = min(j + 250, count + 1)
        w = rng.multinomial(n, np.full(n, 1 / n), size=upto - j) / n
        for v, a in zip(draws, x, strict=True):
            v[j:upto] = w @ a
    own = bills(draws, study, keys, m, True)
    return [*draws, *own.values()]


def score(x, study, keys, m):
    y, c, w, lc, lw = x
    table = bills((y, c, w), study, keys, m)
    table.update(local_calls=lc, local_tokens=lw)
    primary = PRIMARY_A if study == "a" else PRIMARY_B
    main, cap = ("adaptive", "8") if study == "a" else ("all", "0.5")
    for focal, controls in contrasts(study).items():
        for i, k in enumerate(keys[m:]):
            method, point = k.split("|")
            if method != focal:
                continue
            idx = m + i
            for other in controls:
                if other in table:
                    alt = table[other][:, i]
                else:
                    pos = other if other in keys else other + "|" + point
                    alt = y[:, keys.index(pos)]
                confirm = method == main and point == cap and other in primary
                yield (
                    dict(
                        method=method,
                        limit=float(point),
                        comparison=other,
                        primary=confirm,
                        score=y[0, idx],
                        control=alt[0],
                        calls=c[0, idx],
                        tokens=w[0, idx],
                    ),
                    y[:, idx] - alt,
                )


def summarize(study, ledger, names, keys, m, size, conditional, count):
    rng = np.random.default_rng(907974)
    n = len(names)
    weights = np.vstack(
        [
            np.ones(n) / n,
            (np.ones((n, n)) - np.eye(n)) / (n - 1),
            rng.multinomial(n, np.full(n, 1 / n), size=count) / n,
        ]
    )
    draws = [weights @ u for u in ledger]
    rows = []
    for (spec, diff), (second, held) in zip(
        score(draws, study, keys, m), score(conditional, study, keys, m), strict=True
    ):
        assert spec["method"] == second["method"] and spec["comparison"] == second["comparison"]
        assert abs(diff[0] - held[0]) < 1e-10
        leave = diff[1 : n + 1]
        a = diff[1 + n :]
        b = held[1:]
        values = {}
        for prefix, ds in [("domain", a), ("query", b)]:
            p = np.quantile(ds, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
            values.update(
                {
                    prefix + "_" + k: v
                    for k, v in zip(("lo", "hi", "family_lo", "family_hi"), p, strict=True)
                }
            )
        rows.append(
            dict(
                **spec,
                difference=diff[0],
                tasks=n,
                n=sum(size),
                reps=count,
                drop_min=leave.min(),
                drop_max=leave.max(),
                critical=names[leave.argmin()],
                **values,
            )
        )
    return rows


def invoice(study, short=False):
    tag = TAG_A if study == "a" else "forum_b_" + study
    names = TASKS if study == "a" else TEST
    count = 20 if short else DRAWS
    rng = np.random.default_rng(202642)
    tasks = []
    sizes = []
    conditional = None
    keys, m = [], 0
    for name in names:
        with np.load(store(name, tag)) as f:
            if tasks:
                assert keys == f["keys"].tolist() and m == int(f["nfixed"])
            else:
                keys = f["keys"].tolist()
                m = int(f["nfixed"])
            x = [
                np.ascontiguousarray(u, dtype="d")
                for u in (f["metrics"][:, :, 0], f["calls"], f["fees"])
            ]
        sizes.append(len(x[0]))
        v = samples(x, study, keys, m, rng, count)
        if conditional is None:
            conditional = [np.zeros_like(u) for u in v]
        for j, u in enumerate(v):
            conditional[j] += u / len(names)
        tasks.append([u[0].copy() for u in v])
        print(study, name, len(x[0]), flush=True)
    data = [np.stack(u) for u in zip(*tasks, strict=True)]
    compare = summarize(study, data, names, keys, m, sizes, conditional, count)
    panel = pd.read_csv(RESULTS / (tag + "_tasks.csv"))
    result = []
    keep = ["calls", "tokens", *NAMES]
    for (k, g), df in panel.groupby(["method", "subset"]):
        mean = df[keep].mean().to_dict()
        pooled = dict(zip(keep, np.average(df[keep], weights=df.n, axis=0), strict=True))
        for mode, record in [("macro", mean), ("pooled", pooled)]:
            result.append(
                dict(method=k, subset=g, average=mode, tasks=len(df), n=df.n.sum(), **record)
            )
    if not short:
        write(tag + "_diff", compare)
        write(tag, result)
    for r in compare:
        if r["primary"]:
            print(
                study,
                r["method"],
                r["comparison"],
                *[
                    round(r[k], 6)
                    for k in (
                        "score",
                        "control",
                        "difference",
                        "domain_family_lo",
                        "domain_family_hi",
                    )
                ],
                flush=True,
            )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        invoice(job.split("_")[-1], job.startswith("short_"))
