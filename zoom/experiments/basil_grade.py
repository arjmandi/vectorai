"""Reproduce the finite-menu bound and compare against all source-word placements."""

import sys

import numpy as np

from src import borage, saffron
from src import saffron_stats as stats
from src.basil_labels import TAGS, bounds
from src.caraway import normalized
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import WIDTHS, check
from src.saffron_grade import oldtext, per_question
from src.tulip import save
from src.velocity_store import check_seals

from .anise_choose import from_paths
from .common import write
from .fennel_choose import from_saved, public
from .saffron_choices import saved
from .saffron_inputs import choices
from .tarragon_place import read


def events(part, views, flag):
    first = from_saved(part, "fennel")
    extra = from_paths(part, "anise")
    intervals = read("original", part)
    a, b, c, issued = choices(part)
    for j, (e, (s, pos, title, seen, t)) in enumerate(
        zip(borage.requests(part), tags(part), strict=True)
    ):
        check((e.shard, e.j, normalized(e.title)) == (s, pos, title))
        previous = saffron.materialize(first[j], extra[j], intervals[j])
        menu = saffron.materialize(a[j], b[j], c[j])
        result, oracle, book = per_question(e, issued[j], t, menu, views[j], flag)
        historical = oldtext(np.concatenate((previous, menu)), book)
        sizes = [1, bool(t.text), bool(t.long), bool(t.short)]
        z = bounds(e, issued[j], views[j, 0], book)
        for k, r in zip(TAGS, z, strict=True):
            oracle["physical_" + k] = r
        for k in ("all", "pointer", "wide"):
            check((oracle["physical_" + k] >= oracle["oracle_" + k]).all())
        check((z[TAGS.index("word")] >= result["text"][0]).all())
        for key in ("long", "both"):
            check((z[TAGS.index("all_" + key)] >= result[key][flag["safe"] & flag["nested"]]).all())
        yield title, seen, sizes, result, oracle, historical


def reproduce(d, previous, part):
    extra = 3 * len(TAGS)
    result = dict()
    for k in previous:
        a = d[k]
        if k.endswith("_counts"):
            result[k] = a[:, -extra:].copy()
            a = a[:, :-extra]
        if k == "limits":
            a = a[: -len(TAGS)]
        check(np.array_equal(a, previous[k]))
    check(set(d) == set(previous))
    return result


def compare(d, k):
    n, totals, f, _ = stats.open_panel(d, k)
    b = len(stats.old.NAMES)
    names = list(stats.old.NAMES) + list(d["names"]) + list(d["limits"])
    limited = stats.old.DIRECT & stats.old.LIMIT
    idx = np.flatnonzero(np.r_[limited, d["direct"]])
    match = np.flatnonzero(
        np.r_[limited & stats.old.KEEP & stats.old.WIDE, d["direct"] & d["nested"] & d["wide"]]
    )
    x = np.concatenate([f[t] for t in ("earlier", "text", "limits")], 1)
    primary = names.index(saffron.PRIMARY)
    upper = names.index("oracle_all")
    total = x.sum(0)
    actual = total[primary]
    bound = total[upper]
    direct = total[idx].max(0)
    physical = total[names.index("physical_all")]
    check((physical >= bound).all() and (bound >= actual).all())
    entries = []
    for j, w in enumerate(WIDTHS):
        need = int(max(0, direct[j] - actual[j] + 1))
        room = int(physical[j] - actual[j])
        entries.append(
            dict(
                part=k,
                width=w,
                n=int(n.sum()),
                titles=len(n),
                text_gold=totals["text_gold"],
                long_gold=totals["long_gold"],
                reference=total[b, j],
                primary=actual[j],
                direct=direct[j],
                matched=total[match, j].max(),
                menu=bound[j],
                menu_pointer=total[names.index("oracle_pointer"), j],
                menu_wide=total[names.index("oracle_wide"), j],
                ranking=bound[j] - actual[j],
                generator=physical[j] - bound[j],
                commitments=total[names.index("physical_wide"), j] - physical[j],
                wide_cost=total[names.index("physical_cue"), j]
                - total[names.index("physical_wide"), j],
                need=need,
                available=room,
                required_pct=(100 * need / room if room else ("unreachable" if need else 0)),
                **{u: total[names.index("physical_" + u), j] for u in TAGS},
            )
        )
    groups = dict(
        reference=[b],
        primary=[primary],
        menu=[upper],
        direct=idx,
        matched=match,
        **{
            v: [names.index("physical_" + v)]
            for v in ("word", "all", "all_prefix", "all_local", "wide", "key", "pointer", "passage")
        },
    )
    target = {p: names.index("physical_" + p) for p in TAGS if p not in ("all_long", "all_both")}
    paired = stats.rows(k, n, names, stats.DRAWS, x, target, groups, "text")
    return entries, paired


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "replay", "verify"))
    base = "basil_" + part + "_"
    path = RESULTS / (base + "groups.npz")
    check_seals(
        "BASIL-PLAN", "BASIL-CODE", "SAFFRON-GRADE-CODE", "SAFFRON-" + part.upper() + "-GRADED"
    )
    if act != "export":
        check_seals("BASIL-" + part.upper() + "-GRADED")
    with np.load(RESULTS / ("saffron_" + part + "_groups.npz")) as f:
        d = dict(f)
    if act != "replay":
        views, flag = saved(part)
        fresh = stats.pack(events(part, views, flag), part, flag)
        del views
        save(path, reproduce(fresh, d, part))
        del fresh
    with np.load(path) as f:
        for k in stats.PANELS[part]:
            t = k + "_counts"
            d[t] = np.concatenate([d[t], f[t]], axis=1)
    d["limits"] = np.append(d["limits"], ["physical_" + s for s in TAGS])
    rows, pairs = [], []
    for k in stats.PANELS[part]:
        r, p = compare(d, k)
        rows.extend(r)
        pairs.extend(p)
        print("checked", k, len(pairs), flush=True)
    for col, records in [("summary", rows), ("paired", pairs)]:
        if act == "export":
            write(base + col, records)
        check(public(base + col) == [{k: str(v) for k, v in row.items()} for row in records])
    print("verified", part, act, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
