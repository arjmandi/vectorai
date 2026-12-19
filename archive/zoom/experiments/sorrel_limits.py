"""Account for display capacity with source, guard, crop, proposal and planning separated."""

import sys
from collections import Counter

import numpy as np

from src import borage
from src.caraway import normalized
from src.caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from src.chervil_labels import tags
from src.chervil_store import requests
from src.data import RESULTS
from src.guten import WIDTHS, check
from src.sorrel_limits import evaluate
from src.tulip import save
from src.velocity_store import check_seals

from .chervil_decide import from_file
from .common import write
from .fennel_choose import from_saved, public


def panels(part):
    return ["val"] if part == "val" else ["eval", "familiar", "other"]


def pack(mode, part):
    old = mode == "original"
    stream = requests(part) if old else borage.requests(part)
    screens = from_saved(part, "fennel" if old else "borage")
    decisions = (from_file if old else borage.from_file)(part)["choices"]
    titles = {k: [] for k in panels(part)}
    raw = {k: [] for k in panels(part)}
    stats = {k: Counter() for k in panels(part)}
    for i, (e, (s, j, title, seen, t), view, choice) in enumerate(
        zip(stream, tags(part), screens, decisions, strict=True)
    ):
        check((e.shard, e.j, normalized(e.title)) == (s, j, title))
        row, cnt = evaluate(e, t, view, choice)
        if i == 0:
            keys = tuple(row)
            columns = tuple(cnt)
        check(tuple(row) == keys and tuple(cnt) == columns)
        for k in ["val"] if part == "val" else ["eval", "familiar" if seen else "other"]:
            titles[k].append(title)
            raw[k].append(np.stack(list(row.values())))
            stats[k].update(cnt)
        if (i + 1) % 1000 == 0:
            print(mode, part, i + 1, flush=True)
    check(i + 1 == (887 if part == "val" else 7830))
    data = dict(keys=np.array(keys), columns=np.array(columns))
    for k in panels(part):
        x = ordered(aggregate(group_ids(titles[k]), np.array(raw[k], "i")))
        check(0 <= x.min() <= x.max() < 32768)
        data[k + "_totals"] = x.astype("i2")
        data[k + "_features"] = np.asarray([stats[k][key] for key in columns], "d")
    return data


def table(mode, part, d):
    output = []
    stats = []
    keys = d["keys"].tolist()
    for k in panels(part):
        v = d[k + "_totals"].reshape(-1, len(keys), 3)
        info = dict(zip(d["columns"].tolist(), d[k + "_features"], strict=True))
        n = v[:, keys.index("n"), 0]
        check(info["n"] == n.sum() and (n > 0).all())
        stats.append(dict(mode=mode, part=k, **info))
        value = v.sum(0)
        ref = keys.index("display")
        sample = 100 * cluster_boot(v, n)
        for j, key in enumerate(keys):
            for col, width in enumerate(WIDTHS):
                base = 0 if key.startswith("open_") else value[ref, col]
                delta = value[j, col] - base
                interval = ci(
                    sample[:, j, col] - (0 if key.startswith("open_") else sample[:, ref, col]), 3
                )
                output.append(
                    dict(
                        mode=mode,
                        part=k,
                        metric=key,
                        width=width,
                        n=n.sum(),
                        titles=len(n),
                        count=value[j, col],
                        rate=100 * value[j, col] / n.sum(),
                        base=base,
                        delta=100 * delta / n.sum(),
                        **interval,
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
    return dict(contributions=output, consistency=stats)


def run(mode, part, action):
    check(
        mode in ("original", "trained")
        and part in ("val", "eval")
        and action in ("export", "replay", "verify")
    )
    base = "sorrel_" + mode + "_" + part
    check_seals(
        "SORREL-PLAN",
        "SORREL-LIMITS-PLAN",
        "SORREL-GUARD-PLAN",
        "SORREL-LIMIT-CODE",
        "CHERVIL-CORE",
        "CHERVIL-STORE-CODE",
        "CHERVIL-GRADE-CODE",
        "FENNEL-CORE",
        "FENNEL-CHOOSE-CODE",
    )
    if mode == "original":
        check_seals("CHERVIL-" + part.upper() + "-CHOICES", "FENNEL-" + part.upper() + "-CHOICES")
    else:
        check_seals(
            "BORAGE-" + part.upper() + "-CHOICES",
            "BORAGE-" + part.upper() + "-VIEWS",
            "BORAGE-SCORE-CODE",
        )
    if action != "export":
        check_seals(base.replace("_", "-").upper() + "-LIMIT")
    f = RESULTS / (base + "_groups.npz")
    if action != "replay":
        known = pack(mode, part)
        if action == "export":
            save(f, known)
    with np.load(f) as z:
        d = dict(z)
    if action != "replay":
        check(set(d) == set(known) and all(np.array_equal(known[k], x) for k, x in d.items()))
    for suffix, data in table(mode, part, d).items():
        name = base + "_" + suffix
        if action == "export":
            write(name, data)
        check(public(name) == [{k: str(x) for k, x in r.items()} for r in data])
    print("verified", mode, part, action, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
