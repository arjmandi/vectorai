"""Reference-only interventions on a sealed answer law. No input or question omitted."""

import sys

import numpy as np

from src.caraway import normalized
from src.caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from src.chervil_labels import tags
from src.chicory import METRICS, POLICY, SCALE, bounds
from src.data import RESULTS
from src.guten import check
from src.lupine_answer import ARMS, models
from src.lupine_inputs import Sample, observed
from src.mulberry import Page
from src.sumac_data import table
from src.tarragon_stats import PANELS, SIZES
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .lupine_read import restore

ITEMS = 7
N = 1 + ITEMS
M = N + len(ARMS) * len(METRICS)


def group(part):
    bank = models()
    read = restore(part)
    labels = []
    flags = []
    n = SIZES[part][0]
    smallest = np.zeros((n, ITEMS), "i1")
    totals = np.zeros((n, len(ARMS), len(POLICY), len(SCALE)), bool)
    stats = np.zeros((n, len(ARMS), len(METRICS)), bool)
    for i, ((p, a), (s, u, title, seen, t)) in enumerate(
        zip(observed(part), tags(part), strict=True)
    ):
        check((p.shard, p.j, normalized(p.s["title"])) == (s, u, title))
        labels.append(title)
        flags.append(seen)
        if not t.text or any(len(key) == 1 for key in t.text):
            continue
        page = Page.from_reader(p)
        sample = Sample.make(p, a, page)
        k, totals[i], stats[i] = bounds(page, p.bits, sample, t, bank, read, i)
        smallest[i, k] = 1
    check((len(labels), len(set(labels))) == SIZES[part])
    flags = np.array(flags, bool)
    labels = group_ids(labels)
    y = np.column_stack([np.ones(n, "i1"), smallest, stats.reshape(n, -1), totals.reshape(n, -1)])
    out = dict(arms=np.array(ARMS), steps=np.array(POLICY), widths=np.array(SCALE))
    for k, j in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
        a = ordered(aggregate(group_ids(labels[j]), y[j]))
        check((a >= 0).all() and (a <= a[:, :1]).all() and a.max() < 32768)
        out[k] = a.astype("i2")
    return out


def describe(part, key, y):
    n = y[:, 0].astype(int)
    head = y[:, :N].sum(0)
    diag = y[:, N:M].sum(0).reshape(len(ARMS), -1)
    d = y[:, M:].reshape(len(n), len(ARMS), len(POLICY), len(SCALE))
    z = d.sum(0)
    check((z[:, -1] == z[0, -1]).all() and head[2] == 0)
    check((z[:, 1:] >= z[:, :1]).all() and (z[:, :, :1] >= z[:, :, 1:]).all())
    base = dict(
        part=key,
        n=int(n.sum()),
        titles=len(n),
        multi=int(head[1:].sum()),
        unsupported=int(head[1]),
        **{f"size_{i}": int(head[i + 1]) for i in range(2, 7)},
    )
    expected = [r for r in table(f"mulberry_{part}_summary") if r["part"] == key]
    check(
        int(expected[0]["multi"]) == base["multi"]
        and int(expected[0]["multi_supported"]) == z[0, -1, 0]
    )
    check(np.array_equal(z[0, -1, 1:], [int(t["multi_shown"]) for t in expected]))
    actual = [r for r in table(f"lupine_{part}_named") if r["part"] == key]
    rows = []
    for j, key2 in enumerate(ARMS):
        t = next(r for r in actual if r["method"] == "initial_" + key2 + "_mode")
        check(z[j, 0, 0] == int(t["multi_found"]))
        for i, width in enumerate(SCALE):
            rows.append(
                dict(
                    **base,
                    reader=key2,
                    width=width,
                    **dict(zip(METRICS, map(int, diag[j]), strict=True)),
                    **dict(zip(POLICY, map(int, z[j, :, i]), strict=True)),
                )
            )
    v = d[:, ARMS.index("revised")].astype(int)
    x = v[:, 1:] - v[:, :1]
    y = 100 * cluster_boot(x, n, draws=DRAWS)
    paired = []
    for j, name in enumerate(POLICY[1:]):
        for i, width in enumerate(SCALE):
            paired.append(
                dict(
                    **base,
                    reader="revised",
                    width=width,
                    intervention=name,
                    gain=int(x[:, j, i].sum()),
                    points=100 * x[:, j, i].sum() / n.sum(),
                    **ci(y[:, j, i], 3 if i else 1),
                    draws=DRAWS,
                    seed=SEED,
                )
            )
    return rows, paired


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "replay"))
    q = part.upper()
    check_seals(
        "CHICORY-PLAN",
        "CHICORY-CORE",
        "CHICORY-CODE",
        "LUPINE-ANSWER",
        "LUPINE-INPUTS",
        "LUPINE-CORE",
        "LUPINE-READ-CODE",
        "LUPINE-" + q + "-GRADED",
        "MULBERRY-" + q + "-GRADED",
        "MULBERRY-GRADE",
        "MULBERRY-CORE",
    )
    lab = f"chicory_{part}_"
    f = RESULTS / (lab + "titles.npz")
    if act != "export":
        check_seals("CHICORY-" + q + "-GRADED")
        check(f.exists())
    if act != "replay":
        from src.lupine_inputs import lock

        lock(part)
        print("frozen", part, save(f, group(part)), flush=True)
    records = {"summary": [], "paired": []}
    with np.load(f) as z:
        check(
            tuple(z["arms"]) == ARMS and tuple(z["steps"]) == POLICY and tuple(z["widths"]) == SCALE
        )
        for key in PANELS[part]:
            summary, pairs = describe(part, key, z[key])
            records["summary"].extend(summary)
            records["paired"].extend(pairs)
    for k, rows in records.items():
        name = lab + k
        if act == "export":
            write(name, rows)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in rows])
        print("verified", name, act, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
