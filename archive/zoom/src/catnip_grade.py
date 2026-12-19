"""Independent source audit and passage-level evidence for strictly isolated decisions."""

import numpy as np

from .bluebell import LEVELS, View
from .catnip import masks
from .catnip_display import BASE, JOINT, NAMES, NESTED, PRIMARY, Material, audit
from .catnip_features import page
from .guten import check
from .lilac import structure
from .lilac_grade import normalized
from .thistle import witness
from .thistle_panel import COUNTS

LABELS = (
    "groups",
    "required",
    "all",
    "distinct",
    "history",
    "words",
    "versions",
    "empty",
    "lost",
    "affected",
)
FIELDS = ("required", "all", "distinct", "history")


def collect(raw, items, codes):
    groups = structure(raw)
    truth = [normalized(q["label"]) for q in raw]
    owners = {pid: i for i, pid in enumerate(dict.fromkeys(pid for pid, q in groups))}
    counts = np.zeros((len(owners), len(NAMES), len(LEVELS), len(LABELS)), "i")
    check(codes.shape == (len(raw), len(NAMES), 4) and len(raw) == len(items))
    for (pid, _), members in groups.items():
        ids = list(members.values())
        sources = [items[i] for i in ids]
        pages = [page(q)[0] for q in sources]
        seen = codes[ids]
        pairs, opts = witness(pages)
        target = sum(1 << j for j, (a, b) in enumerate(pairs) if truth[ids[a]] != truth[ids[b]])
        coverage = np.zeros_like(seen[0])
        shown = []
        shared = {}
        texts = []
        for item, body, menu, views in zip(sources, pages, opts, seen, strict=True):
            mat = Material.from_item(item)
            n = len(body.units)
            coverage |= masks(views, [b for cost, b in menu], n)
            costs, loss, _ = audit(item, views)
            unique, back = np.unique(views.ravel(), return_inverse=True)
            index = []
            lookup = []
            for j in unique:
                pieces = mat.display(int(j))
                clean = tuple(body.units[h] for h in pieces[0])
                # Verify absence by exact searches, separately from the bitset logic below.
                lookup.append(clean)
                rendered = View(0, *pieces).rendered()
                index.append(shared.setdefault(rendered, len(shared)))
            shown.append(np.array(index)[back].reshape(views.shape))
            texts.append((lookup, back.reshape(views.shape)))
            t = counts[owners[pid]]
            t[:, :, 5] += costs
            t[:, :, 6] += 1
            t[:, :, 7] += views == 0
            lost = np.zeros_like(costs)
            lengths = np.diff(mat.guard.bounds)
            units = np.arange(n)
            for w in range(1, 4):
                dropped = views[:, w - 1] & ~views[:, w]
                lost[:, w] = ((dropped[:, None] >> units) & 1) @ lengths
            check(np.array_equal(loss, lost.sum(1)))
            t[:, :, 8] += lost
            t[:, :, 9] += lost > 0
        distinct = np.ones_like(coverage, dtype=bool)
        history = distinct.copy()
        for j, (a, b) in enumerate(pairs):
            seats = []
            for c, d in ((a, b), (b, a)):
                lookup, where = texts[c]
                haystack = " " + " ".join(pages[d].words) + " "
                z = np.array(
                    [
                        any((" " + " ".join(s) + " ") not in haystack for s in group)
                        for group in lookup
                    ]
                )
                seats.append(z[where])
            check(np.array_equal(seats[0] | seats[1], (coverage & (1 << j)) != 0))
            if target >> j & 1:
                different = shown[a] != shown[b]
                distinct &= different
                history &= np.maximum.accumulate(different, axis=1)
        t = counts[owners[pid]]
        t[:, :, 0] += 1
        t[:, :, 1] += coverage & target == target
        t[:, :, 2] += coverage == (1 << len(pairs)) - 1
        t[:, :, 3] += distinct
        t[:, :, 4] += history
    check((counts[:, NESTED, :, 8:] == 0).all())
    check((np.diff(counts[:, NESTED, :, 1:3], axis=2) >= 0).all())
    check((counts[:, :, :, 4] >= counts[:, :, :, 3]).all())
    check((counts[:, :, 3, 1:3] == counts[:, :, 3, :1]).all())
    return counts


def verify(counts, reference):
    old = dict(zip(COUNTS, reference.T.swapaxes(1, 2), strict=True))
    check(counts.shape == (len(reference), len(NAMES), 4, len(LABELS)))
    for j, key in enumerate(("n", "shown", "all_shown", "same_now", "same_history")):
        v = old[key] if j <= 2 else old["n"] - old[key]
        check(np.array_equal(counts[:, 0, :, j], v))
    check(np.all(counts[:, :, :, 0] == counts[:, :1, :, 0]))
    check(np.all(counts[:, :, :, 6] == counts[:, :1, :, 6]))
    check(np.all(counts[:, :, :, 5] <= counts[:, :, :, 6] * np.asarray(LEVELS)))
    check(not counts[:, NESTED, :, 8:].any())


def summarize(part, counts):
    rows = []
    for i, totals in enumerate(counts.sum(0)):
        for w, cell in enumerate(totals):
            data = dict(zip(LABELS, map(int, cell), strict=True))
            rows.append(
                dict(
                    part=part,
                    policy=NAMES[i],
                    width=LEVELS[w],
                    joint=int(JOINT[i]),
                    nested=int(NESTED[i]),
                    primary=int(PRIMARY[i]),
                    **data,
                )
            )
    return rows


def chosen(counts):
    total = counts.sum(0)[:, 1:3].sum(1)
    out = []
    for tag, use in (
        ("primary", PRIMARY),
        ("direct", ~PRIMARY & NESTED),
        ("simple", BASE & NESTED),
    ):
        k = max(np.flatnonzero(use), key=lambda j: (total[j, 1], total[j, 2], -j))
        out.append(
            dict(
                goal=tag,
                index=int(k),
                name=NAMES[k],
                possible=int(total[k, 0]),
                exposed=int(total[k, 1]),
                all=int(total[k, 2]),
            )
        )
    return out


def cohorts(selection):
    chosen = {r["goal"]: int(r["index"]) for r in selection}
    check(all(NAMES[int(r["index"])] == r["name"] for r in selection))
    check(PRIMARY[chosen["primary"]])
    v = np.arange(len(NAMES))
    return chosen, dict(
        earlier=v == 0,
        selected=v == chosen["direct"],
        simple=v == chosen["simple"],
        nested=~PRIMARY & NESTED,
        regular=~JOINT,
        independent=~NESTED,
        direct=~PRIMARY,
    )
