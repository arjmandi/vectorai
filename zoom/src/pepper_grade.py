"""Independent word and passage audit and paired comparisons for new paths."""

import numpy as np

from . import pepper, saffron
from . import saffron_stats as old
from .basil_labels import TAGS
from .caraway_scope import Scope
from .caraway_stats import DRAWS
from .fennel_labels import screen
from .guten import WIDTHS, check
from .saffron_grade import retained
from .tarragon_labels import common

FIELDS = ("text", "long", "both", "correct", "exact")


def inspect(e, issued, t, ref, z, earlier, limits, book):
    check(z.shape == (len(pepper.NAMES), 3, 3, 2))
    wide = Scope.make(e.bits, "wide")
    cue = Scope.make(e.bits, "cue")
    a, b = z[..., 0], z[..., 1]
    use = a >= 0
    check((a[~use] == -1).all() and (b[~use] == -1).all())
    check((a[use] < b[use]).all() and b.max() <= len(e.ids))
    check((~use[..., 1:] | (use[..., :-1] & (a[..., 1:] > b[..., :-1]))).all())
    price = (b - a).sum(2)
    check((price <= WIDTHS).all() and cue.valid[z].all())
    cuts = z[(z > 0) & (z < len(e.ids))]
    check((e.ids[cuts - 1] < e.ids[cuts]).all())
    nested = (
        (a[:, 1:, None, :] <= a[:, :-1, :, None]) & (b[:, 1:, None, :] >= b[:, :-1, :, None])
    ).any(-1) | ~use[:, :-1]
    check(nested.all())
    guard = wide.valid[z].all(axis=(-1, -2))
    check(guard[pepper.WIDE].all())
    clipped = retained(ref, z, e.ids.searchsorted(e.cs[:, :2]))
    pins = retained(ref, z, saffron.components(e, issued))
    check(clipped[pepper.SAFE].all() and pins[pepper.PIN].all())
    metrics = dict(
        words=price,
        runs=use.sum(2),
        empty=price == 0,
        broken=~guard,
        passage_loss=~clipped,
        pointer_loss=~pins,
        earlier_loss=np.zeros_like(price),
    )
    metrics.update(screen(z, book))
    metrics.update(common(z, e, issued, t, None))
    for k in ("text", "long", "both", "correct", "exact", "located", "pair"):
        y = metrics[k].astype(bool)
        refhit = earlier[k][0].astype(bool)
        metrics[k + "_gain"] = y & ~refhit
        metrics[k + "_loss"] = ~y & refhit
    for k in ("long", "correct", "exact", "located"):
        check(not metrics[k + "_loss"][pepper.SAFE].any())
    for k, v in (("text", "all"), ("long", "all_long"), ("both", "all_both")):
        check((metrics[k][pepper.SAFE] <= limits["physical_" + v]).all())
    for mask, tag in (
        (pepper.WIDE, "wide"),
        (pepper.PIN, "pointer"),
        (np.ones(len(z), bool), "cue"),
    ):
        check((metrics["text"][mask] <= limits["physical_" + tag]).all())
    return metrics


def choice(text):
    check(text.shape == (len(pepper.NAMES), 3))
    return max(
        np.flatnonzero(pepper.SAFE & ~pepper.DIRECT),
        key=lambda i: (int(text[i].sum()), int(text[i].min()), -int(i)),
    )


def shape(d, k):
    total = dict(zip(d["measures"], d[k + "_sum"], strict=True))
    data = d[k + "_counts"]
    z = data.reshape(len(data), len(FIELDS), len(pepper.NAMES), 3)
    for j, key in enumerate(FIELDS):
        check(np.array_equal(z[:, j].sum(0), total[key]))
    return total, dict(zip(FIELDS, z.transpose(1, 0, 2, 3), strict=True))


def describe(d, k, chosen, prior):
    costs, _ = shape(d, k)
    n, totals, _, _ = old.open_panel(prior, k)
    records = []
    for i, r in enumerate(pepper.CASES):
        for j, w in enumerate(WIDTHS):
            m = {t: float(v[i, j]) for t, v in costs.items()}
            row = dict(
                part=k,
                name=r.name,
                width=w,
                n=int(n.sum()),
                titles=len(n),
                primary=int(i == pepper.MAIN_ID),
                selected=int(i == chosen),
                direct=int(pepper.DIRECT[i]),
                safe=int(pepper.SAFE[i]),
                pointer=int(pepper.PIN[i]),
                wide=int(pepper.WIDE[i]),
                **{tag: v for tag, v in totals.items() if tag != "n"},
                **m,
                coverage=100 * m["text"] / n.sum(),
                f1=200 * m["correct"] / max(1, m["given"] + totals["short_gold"]),
                source_f1=200 * m["located"] / max(1, m["offered"] + totals["long_gold"]),
            )
            records.append(row)
    return records


def paired(d, k, chosen, prior, ceilings):
    n, _, a, _ = old.open_panel(prior, k)
    _, r = shape(d, k)
    sizes = len(n)
    v = ceilings[k + "_counts"].reshape(sizes, len(TAGS), 3)
    oldnames = list(prior["names"])
    outcomes = []
    for metric in FIELDS:
        common = metric != "exact"
        use = metric == "text"
        # Earlier exact counts in the shared archive were aggregate, not paired.
        arrays = []
        names = []
        direct = []
        wide = []
        safe = []
        if use:
            arrays.append(a["earlier"])
            names.extend(old.old.NAMES)
            direct.extend(old.old.DIRECT & old.old.LIMIT)
            wide.extend(old.old.WIDE & old.old.KEEP)
            safe.extend(np.zeros(len(old.old.NAMES), bool))
        if common:
            arrays.append(a[metric])
            names.extend(oldnames)
            direct.extend(prior["direct"])
            wide.extend(prior["wide"] & prior["nested"])
            safe.extend(prior["safe"] & prior["nested"])
        b = len(names)
        arrays.append(r[metric])
        names.extend("path_" + str(t) for t in pepper.NAMES)
        direct.extend(pepper.DIRECT)
        wide.extend(pepper.WIDE)
        safe.extend(pepper.SAFE)
        ids = np.asarray(direct)
        groups = dict(
            direct=np.flatnonzero(ids),
            matched=np.flatnonzero(ids & np.array(wide)),
            protected=np.flatnonzero(ids & np.array(safe)),
            new_direct=b + np.flatnonzero(pepper.DIRECT),
        )
        if common:
            groups.update(
                reference=[names.index("commitment")], regression=[names.index(saffron.PRIMARY)]
            )
        if use:
            groups["prior_direct"] = np.flatnonzero(ids[:b])
            groups["menu"] = [len(names)]
            arrays.append(a["limits"][:, [list(prior["limits"]).index("oracle_all")]])
            names.append("prior_ceiling")
        if metric in ("text", "long", "both"):
            bound = {"text": "all", "long": "all_long", "both": "all_both"}[metric]
            groups["physical"] = [len(names)]
            arrays.append(v[:, [TAGS.index(bound)]])
            names.append("physical_" + bound)
        for tag, i in (("primary", pepper.MAIN_ID), ("selected", chosen)):
            base = pepper.NAMES[i]
            for t in ("one", "crop", "plain_arithmetic", "plain_geometric"):
                groups[tag + "_" + t] = [b + pepper.NAMES.index(base.replace("_solve_", f"_{t}_"))]
        for cap in (24, 768):
            groups["cap_" + str(cap)] = [
                b + pepper.NAMES.index(pepper.MAIN.replace("_256_", f"_{cap}_"))
            ]
        target = {"primary": b + pepper.MAIN_ID, "selected": b + chosen}
        x = np.concatenate(arrays, axis=1)
        check(x.shape == (sizes, len(names), 3) and np.all(x <= n[:, None, None]))
        outcomes.extend(old.rows(k, n, names, DRAWS, x, target, groups, metric))
    return outcomes
