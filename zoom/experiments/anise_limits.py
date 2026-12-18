"""A geometry-only oracle. It cannot issue or change a view."""

import sys

import numpy as np

from src.anise_limits import limits
from src.caraway import normalized
from src.caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from src.chervil_labels import tags
from src.chervil_store import requests
from src.data import RESULTS
from src.fennel import NAMES, POLICIES
from src.guten import WIDTHS, check
from src.velocity_store import check_seals

from .chervil_decide import from_file, thresholds
from .common import write
from .fennel_choose import accepted, from_saved, public


def unpack(z):
    return [tuple((a, b) for a, b in pages if a >= 0) for pages in z.tolist()]


def build(which):
    h = NAMES.index(public("fennel_selection")[0]["primary"])
    check(POLICIES[h].nested and POLICIES[h + 1].name == NAMES[h][:-4] + "free")
    views = from_saved(which)
    issued = accepted(from_file(which), thresholds())
    data = []
    for e, (s, j, title, seen, t), z, d in zip(
        requests(which), tags(which), views, issued, strict=True
    ):
        check((e.shard, e.j, normalized(e.title)) == (s, j, title))
        keys, row = limits(e, t, unpack(z[h]), unpack(z[h + 1]), d[POLICIES[h].index, 1])
        data.append((title, seen, row))
    labels, known, values = zip(*data, strict=True)
    in_use = np.asarray(known, bool)
    out = dict(keys=keys)
    for k, keep in (
        {which: np.ones(len(labels), bool)}
        if which == "val"
        else {"eval": np.ones(len(labels), bool), "familiar": in_use, "other": ~in_use}
    ).items():
        x = aggregate(group_ids(np.array(labels)[keep]), np.array(values)[keep])
        check(x.max() < 32768)
        out[k] = ordered(x).astype("i2")
    return out


def describe(d, part):
    keys = d["keys"].tolist()
    counts = d[part].reshape(-1, len(keys), 3)
    v = counts[:, keys.index("n"), 0]
    total = counts.sum(0)
    n = int(v.sum())
    values = dict(zip(keys, total, strict=True))
    check(
        (
            sum(
                values[k]
                for k in (
                    "impossible",
                    "cue_extra",
                    "wide_extra",
                    "pin_extra",
                    "earlier_extra",
                    "unplaced",
                    "actual",
                )
            )
            == values["text"]
        ).all()
    )
    check((values["lost"] == values["prevented"] + values["recoverable"]).all())
    check((values["twin"] - values["actual"] == values["lost"] - values["won"]).all())
    rows = [
        dict(part=part, width=w, titles=len(v), **{k: int(values[k][j]) for k in keys})
        for j, w in enumerate(WIDTHS)
    ]
    boot = 100 * cluster_boot(counts, v)
    pairs = []
    for k in (
        "cue_extra",
        "wide_extra",
        "pin_extra",
        "earlier_extra",
        "unplaced",
        "recoverable",
        "prevented",
    ):
        for j, w in enumerate(WIDTHS):
            z = boot[:, keys.index(k), j]
            pairs.append(
                dict(
                    part=part,
                    width=w,
                    n=n,
                    titles=len(v),
                    loss=k,
                    rate=100 * values[k][j] / n,
                    **ci(z, 3),
                    seed=SEED,
                    draws=DRAWS,
                )
            )
    return rows, pairs


def run(which, action):
    check(which in ("val", "eval") and action in ("export", "replay", "verify"))
    check_seals(
        "ANISE-PLAN", "ANISE-LIMIT-CODE", "FENNEL-SELECTED", "FENNEL-" + which.upper() + "-CHOICES"
    )
    if which == "eval":
        check_seals("CARAWAY-LOCK-PLAN", "CARAWAY-EVAL-PREDICTIONS", "FENNEL-GRADED")
    if action != "export":
        check_seals("ANISE-" + which.upper() + "-LIMIT")
    base = "anise_" + which
    f = RESULTS / (base + "_groups.npz")
    if action != "replay":
        known = build(which)
        if action == "export":
            np.savez_compressed(f, **known)
    with np.load(f) as z:
        d = dict(z)
    if action != "replay":
        check(set(d) == set(known) and all(np.array_equal(known[k], v) for k, v in d.items()))
    rows = []
    pairs = []
    for part in ("val",) if which == "val" else ("eval", "familiar", "other"):
        x, y = describe(d, part)
        rows += x
        pairs += y
    summary = public("fennel_" + which + "_screens")
    for row in rows:
        prior = next(
            x
            for x in summary
            if x["part"] == row["part"] and x["primary"] == "1" and int(x["width"]) == row["width"]
        )
        check(row["actual"] == int(prior["text"]) and row["text"] == int(prior["text_gold"]))
    for suffix, data in (("limits", rows), ("uncertainty", pairs)):
        name = base + "_" + suffix
        if action == "export":
            write(name, data)
        check(public(name) == [{k: str(v) for k, v in row.items()} for row in data])
    print("verified", which, action, len(rows), len(pairs))


if __name__ == "__main__":
    run(*sys.argv[1:])
