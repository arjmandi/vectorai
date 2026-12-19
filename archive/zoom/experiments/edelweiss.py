"""Measure how many decisions fail even with a group-specific preference oracle."""

import sys

import numpy as np

from src.clover import SIZES
from src.clover_compare import weights
from src.data import RESULTS
from src.edelweiss_counts import LEVELS, PAIRS, RESPONSE, TALLY, certify, markers
from src.guten import check
from src.lilac_grade import DRAWS, SEED
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def verify(part, names, b, x):
    certify(b, x)
    size = 115 if part == "dev" else 700
    check(
        b.shape == (size, len(names), 2, 5, len(TALLY))
        and x.shape == (size, len(names), 3, 2, 4, len(RESPONSE))
    )
    check((b[:, :, :, :, 0] == b[:, 0:1, :, :1, 0]).all())
    check((x[:, :, :, :, :, 0] == x[:, 0:1, :, :, :1, 0]).all())
    hist = table("jonquil_" + part + "_summary")
    changes = table("jonquil_" + part + "_changes")
    for j, key in enumerate(names):
        if key.startswith("large_"):
            continue
        if key.startswith("blend_"):
            if part == "dev":
                continue
            target = key.removeprefix("blend_")
            k = next(r["name"] for r in table("lavender_dev_choice") if r["group"] == target)
            data = table("lavender_summary")
            moves = table("lavender_changes")
        else:
            target = k = key
            data, moves = hist, changes
        rows = [r for r in data if r["name"] == k]
        check(len(rows) == 4)
        for t, r in enumerate(rows):
            check(str(SIZES[t]) == r["width"])
            for h, g in enumerate(("available", "quartets")):
                check(int(r[g]) == b[:, j, h, t, 1].sum())
                check(int(r[g + "_through"]) == b[:, j, h, 4, 1].sum())
        rows = [r for r in moves if r["target"] == target]
        check(len(rows) == 24)
        for r in rows:
            i = PAIRS.index(r["edit"])
            t = SIZES.index(int(r["width"]))
            v = x[:, j, i, int(r["should_change"]), t].sum(0)
            for tag in ("n", "correct", "changed", "failed"):
                check(int(r[tag]) == v[RESPONSE.index(tag)])


def summarize(part, names, b, x):
    out = []
    stages = []
    for j, name in enumerate(names):
        for h, g in enumerate(("all", "quartets")):
            for t, w in enumerate(LEVELS):
                out.append(
                    dict(
                        part=part,
                        reader=name,
                        groups=g,
                        width=w,
                        **dict(zip(TALLY, map(int, b[:, j, h, t].sum(0)), strict=True)),
                    )
                )
        for i, k in enumerate(PAIRS):
            for d in (0, 1):
                for t, w in enumerate(SIZES):
                    stages.append(
                        dict(
                            part=part,
                            reader=name,
                            edit=k,
                            should_change=d,
                            width=w,
                            **dict(zip(RESPONSE, map(int, x[:, j, i, d, t].sum(0)), strict=True)),
                        )
                    )
    return out, stages


def intervals(part, names, b, x, draws=DRAWS):
    w = weights(len(b), draws)
    target = names.index("group_joint")
    rows = []

    def emit(source, level, key, values, counts, other):
        for j, t in enumerate(names):
            v = values[:, j] - other[:, j]
            lower, upper = np.quantile(v[1:], [0.025, 0.975])
            rows.append(
                dict(
                    part=part,
                    source=source,
                    width=level,
                    metric=key,
                    reader=t,
                    n=int(counts.sum()),
                    passages=len(w[0]),
                    mine=values[0, j],
                    reference=other[0, j],
                    delta=v[0],
                    low=lower,
                    high=upper,
                    draws=draws,
                    seed=SEED,
                )
            )

    def comparison(source, level, data, measures, a, c):
        n = data[:, 0, 0]
        den = w @ n.astype("f")
        check(den.min() > 0 and n.max() * len(n) < 2**24)
        array = data[:, :, [measures.index(i) for i in (a, c)]]
        simulation = (
            (w @ array.reshape(len(n), -1).astype("f")).reshape(len(w), len(names), 2).astype("d")
            * 100
            / den[:, None, None]
        )
        zero = np.zeros_like(simulation[:, :, 0])
        prior = None
        for i, k in enumerate((a, c)):
            values = simulation[:, :, i]
            emit(source, level, k, values, n, zero)
            emit(
                source,
                level,
                k + "_vs_group_joint",
                values,
                n,
                np.broadcast_to(values[:, target : target + 1], values.shape),
            )
            if prior is not None:
                emit(source, level, "opportunity", values, n, prior)
            prior = values

    for h, g in enumerate(("all", "quartets")):
        for t, v in enumerate(LEVELS):
            comparison(g, v, b[:, :, h, t], TALLY, "correct", "can")
    for i, typ in enumerate(PAIRS):
        if typ == "paraphrase":
            continue
        for t, v in enumerate(SIZES):
            comparison(typ, v, x[:, :, i, 1, t], RESPONSE, "correct", "positive")
    return rows


def run(part, act):
    check(part in ("dev", "test") and act in ("export", "verify", "replay"))
    pre = "EDELWEISS-" + part.upper()
    check_seals(
        "EDELWEISS-PLAN",
        "EDELWEISS-CORE",
        "EDELWEISS-COUNT",
        "EDELWEISS-CODE",
        "JONQUIL-" + part.upper() + "-GRADED",
        "LAVENDER-GRADED",
    )
    if act != "export":
        check_seals(pre + "-GRADED")
    root = f"edelweiss_{part}_"
    path = RESULTS / (root + "passages.npz")
    if act != "replay":
        from .edelweiss_source import readers
        from .lilac_inputs import dataset

        raw = dataset(part)
        names = []
        tallies = []
        pairs = []
        for name, z in readers(part):
            a, c = markers(raw, z)
            names.append(name)
            tallies.append(a)
            pairs.append(c)
            print("computed", part, name, len(a), flush=True)
        data = dict(
            names=np.asarray(names), blocks=np.stack(tallies, axis=1), pairs=np.stack(pairs, axis=1)
        )
        verify(part, names, data["blocks"], data["pairs"])
        if act == "export":
            print("sealed", part, save(path, data), flush=True)
        else:
            with np.load(path) as previous:
                check(all(np.array_equal(previous[k], q) for k, q in data.items()))
    with np.load(path) as f:
        names = f["names"].tolist()
        b, x = f["blocks"], f["pairs"]
    verify(part, names, b, x)
    a, c = summarize(part, names, b, x)
    for k, y in (("summary", a), ("edits", c), ("paired", intervals(part, names, b, x))):
        tag = root + k
        if act == "export":
            write(tag, y)
        check(table(tag) == [{key: str(value) for key, value in t.items()} for t in y])
        print("verified", tag, len(y), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
