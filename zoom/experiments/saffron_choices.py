"""Select at each width with no access to answers or human-graded outcomes."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, RESULTS
from src.guten import WIDTHS, check
from src.saffron import FIXED, PRIMARY, flags, nesting, optimize, plan, rank
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .fennel_choose import public
from .saffron_inputs import records


def path(part):
    check(part in ("val", "eval"))
    return CACHE / "caraway" / f"saffron-{part}-selections.npz"


def model():
    check_seals(
        "SAFFRON-PLAN",
        "SAFFRON-PATH-PLAN",
        "SAFFRON-CORE",
        "SAFFRON-FIT-CODE",
        "SAFFRON-FITTED",
        "SAFFRON-CHOICE-CODE",
    )
    with np.load(RESULTS / "saffron_fit.npz") as f:
        keys = tuple(f["features"])
        return keys, f["fit"], list(plan(keys))


def saved(part):
    check_seals("SAFFRON-" + part.upper() + "-CHOICES")
    (_, _, options) = model()
    expected = flags(options)
    rows = public("saffron_" + part + "_choices")
    check(len(rows) == 3 and {row["sha"] for row in rows} == {digest(path(part))})
    with np.load(path(part)) as f:
        check(all(np.array_equal(f[k], v) for k, v in expected.items()))
        v = f["views"]
    check(v.shape == ((887 if part == "val" else 7830), len(options) + 1, 3, 3, 2))
    check(FIXED in expected["names"] and PRIMARY in expected["names"])
    return v, expected


def generate(part):
    keys, fit, options = model()
    flag = flags(options)
    chosen = flag["names"].tolist().index(PRIMARY)
    n = 887 if part == "val" else 7830
    z = np.empty((n, len(options) + 1, 3, 3, 2), "i")
    counts = []
    clock0 = clock()
    for j, (e, m, names, x) in enumerate(records(part)):
        check(names == keys)
        score = rank(keys, x, fit)
        idx = optimize(m, options, score)
        screens = m.z[idx]
        check((idx[0] == np.flatnonzero(m.first)).all())
        check(m.source[idx[flag["safe"]]].all())
        check(m.pin[idx[flag["pointer"]]].all())
        check(m.wide[idx[flag["wide"]]].all())
        check(nesting(screens[flag["nested"]]).all())
        check((m.direct | m.first)[idx[flag["limited"]]].all())
        active = screens[..., 0] >= 0
        check(np.all(np.where(active, screens[..., 1] - screens[..., 0], 0).sum(-1) <= WIDTHS))
        cut = screens[(screens > 0) & (screens < len(e.ids))]
        check((e.ids[cut] > e.ids[cut - 1]).all())
        z[j] = screens

        def number(mask, starts=m.ptr[:-1]):
            return np.add.reduceat(mask.astype("i"), starts)

        counts.append(
            [
                np.diff(m.ptr),
                number(m.direct),
                number(m.wide),
                number(m.wide & m.source),
                m.count,
                m.locked,
                m.count > 0,
                m.locked > 0,
                idx[chosen] != idx[0],
                m.direct[idx[chosen]],
                np.sum(idx[flag["limited"]] == idx[0], axis=0),
                np.repeat(
                    int(np.sum(e.ids.searchsorted(e.cs[:, 0]) == e.ids.searchsorted(e.cs[:, 1]))), 3
                ),
            ]
        )
        if (j + 1) % 250 == 0:
            print(part, j + 1, round(clock() - clock0, 3), flush=True)
    check(j + 1 == n)
    shapecount = np.sum(counts, 0, dtype=np.int64)
    fields = "menus direct wide safe passages pointer_parts has_passage has_pointer changed from_direct reference_uses empty_public".split()
    sha = save(path(part), dict(**flag, views=z))
    out = [
        dict(
            part=part,
            width=w,
            n=n,
            options=len(z[0]),
            primary=PRIMARY,
            **dict(zip(fields, shapecount[:, k], strict=True)),
            bytes=path(part).stat().st_size,
            sha=sha,
        )
        for k, w in enumerate(WIDTHS)
    ]
    return out


def run(part, act):
    check(act in ("export", "verify"))
    rows = generate(part)
    if act == "export":
        write("saffron_" + part + "_choices", rows)
    else:
        saved(part)
    check(
        public("saffron_" + part + "_choices")
        == [{k: str(v) for k, v in row.items()} for row in rows]
    )
    print("verified", part, act, rows[0]["sha"])


if __name__ == "__main__":
    run(*sys.argv[1:])
