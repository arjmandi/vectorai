"""Cross the changes in evidence with changes in correctness of full edit groups."""

from itertools import combinations, product

import numpy as np

from .catnip_display import Material
from .catnip_features import page
from .clover import SIZES, Policy
from .clover_compare import panel, weights
from .clover_grade import METRICS, TRAJECTORY
from .guten import check
from .jonquil import DISPLAYS
from .lavender import ADAPTERS
from .lavender_grade import record
from .lilac import structure
from .lilac_grade import DRAWS, normalized
from .myrtle import labels
from .myrtle_grade import joined

CONFIGS = tuple(product(DISPLAYS, ADAPTERS))
POLICIES = tuple(Policy("jonquil", k + "_" + m, k, "read", m, 1) for k, m in CONFIGS)
STATES = ("neither", "gained", "lost", "both")


def table2(x, y):
    # First index indicates previous evidence, second index current evidence.
    a = 2 * x.astype(int) + y.astype(int)
    check(a.min() >= 0 and a.max() < 4)
    return a


def visible(items, codes, truth):
    """Literal comparison with each other complete passage in this group."""
    view = []
    whole = []
    for q, h in zip(items, codes, strict=True):
        m = Material.from_item(q)
        g = page(q)[0]
        body = " " + " ".join(g.words) + " "
        whole.append(body)
        lookup = {
            int(t): [" " + " ".join(g.units[j]) + " " for j in m.display(int(t))[0]]
            for t in np.unique(h)
        }
        view.append(lookup)
    seen = np.ones_like(codes[0], bool)
    for i, j in combinations(range(len(items)), 2):
        if truth[i] == truth[j]:
            continue
        found = np.zeros_like(seen)
        for a, b in ((i, j), (j, i)):
            for mask, phrases in view[a].items():
                if any(text not in whole[b] for text in phrases):
                    found |= codes[a] == mask
        seen &= found
    return seen


def crossing(raw, items, codes, vote):
    groups = structure(raw)
    owner = {s: i for i, s in enumerate(dict.fromkeys(key[0] for key in groups))}
    truth = labels(raw)
    answer = [normalized(r["label"]) for r in raw]
    result = np.zeros((len(owner), len(CONFIGS), 4, 4, 4), dtype="u2")
    check(vote.shape == (len(raw), 4, len(CONFIGS)))
    check(codes.shape == (len(raw), len(DISPLAYS), 4))
    for (pid, _), members in groups.items():
        ids = list(members.values())
        shown = visible([items[j] for j in ids], codes[ids], [answer[j] for j in ids])
        correct = (truth[ids, None, None] == vote[ids]).all(0).T
        for j, (display, mode) in enumerate(CONFIGS):
            key = CONFIGS.index(("earlier", mode))
            a = table2(shown[0], shown[DISPLAYS.index(display)])
            b = table2(correct[key], correct[j])
            result[owner[pid], j, np.arange(4), a, b] += 1
    return result


def audit(x, prior, report):
    check(x.shape == (len(prior), len(CONFIGS), 4, 4, 4))
    for j, (display, mode) in enumerate(CONFIGS):
        a, b = 0, DISPLAYS.index(display)
        k = CONFIGS.index(("earlier", mode))
        mat = x[:, j]
        check(np.array_equal(mat.sum((2, 3)), prior[:, a, :, 0]))
        check(np.array_equal(mat[:, :, 2:, :].sum((2, 3)), prior[:, a, :, 1]))
        check(np.array_equal(mat[:, :, 1::2, :].sum((2, 3)), prior[:, b, :, 1]))
        check(np.array_equal(mat[:, :, :, 2:].sum((2, 3)), report["values"][:, :, k, 2]))
        check(np.array_equal(mat[:, :, :, 1::2].sum((2, 3)), report["values"][:, :, j, 2]))
        for side in (0, -1):
            check(not mat[:, side, 1:3].any() and not mat[:, side, :, 1:3].any())
        if a == b:
            check(not mat[:, :, 1:3].any() and not mat[:, :, :, 1:3].any())


def summarize(part, x):
    rows = []
    for (display, reader), cells in zip(CONFIGS, x.sum(0), strict=True):
        for width, tab in zip(SIZES, cells, strict=True):
            for state, values in zip(STATES, tab, strict=True):
                a, b, c, d = map(int, values)
                rows.append(
                    dict(
                        part=part,
                        display=display,
                        reader=reader,
                        width=width,
                        evidence=state,
                        n=a + b + c + d,
                        neither=a,
                        gained=b,
                        lost=c,
                        both=d,
                        earlier=c + d,
                        now=b + d,
                        net=b - c,
                    )
                )
    return rows


def compare(reports, draws=DRAWS):
    names, base = joined(reports)
    w = weights(len(base), draws)
    m = len(CONFIGS)
    out = []

    def stream(metric, x, count, through):
        values = panel(x, count, w)
        for mode in ADAPTERS:
            j = CONFIGS.index(("group", mode))
            pools = {k: [CONFIGS.index((k, mode))] for k in ("earlier", "ordinary", "simple")}
            pools["other_reader"] = [
                CONFIGS.index(("group", next(k for k in ADAPTERS if k != mode)))
            ]
            pools["other_screens"] = [h for h, z in enumerate(CONFIGS) if z[0] != "group"]
            pools["matched"] = [h for h in range(m) if h != j]
            if len(names) > m:
                pools["earlier_panel"] = list(range(m, len(names)))
                pools["all"] = [h for h in range(len(names)) if h != j]
            for key, ids in pools.items():
                lead = np.asarray(ids)[values[0][:, ids].argmax(1)]
                right = values[:, :, ids].max(2)
                out.extend(
                    record(
                        mode, key, metric, names, values, j, lead, right, ids, count, draws, through
                    )
                )

    for j, key in enumerate(METRICS):
        x = np.concatenate([d["values"][..., j] for _, d in reports], axis=2)
        stream(key, x, base[:, j], False)
    for j, key in enumerate(TRAJECTORY):
        x = np.concatenate([d["all_three"][:, :, j] for _, d in reports], axis=1)
        stream(key, x[:, None, :], base[:, (0, 2, 3)[j]], True)
    return out
