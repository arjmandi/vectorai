"""Same-floor comparisons with the complete earlier rank menu and conditional search."""

import numpy as np

from .guten import check
from .tamarind_grade import BASE, METRICS, SLACK, STRICT, by_article, fields
from .tamarind_residual import NAMES as EXTRA
from .tamarind_search import MENU, K
from .tamarind_search import NAMES as OLD

SEED = 813777
NAMES = OLD + EXTRA
PANELS = {"focus": "idf_residual_blend", "residual": "_residual_", "direct": ""}


def students(x, labels):
    check(x.shape == (len(EXTRA), len(labels), K))
    records = []
    for a in x:
        ok = a == labels[:, None]
        check((ok.sum(1) <= 1).all())
        records.append(np.where(ok.any(1), ok.argmax(1) + 1, K + 1))
    return np.asarray(records, "u1")


def aggregate(x, cluster):
    check(len(x) == len(NAMES) == len(set(NAMES)) == 864 and len(cluster) == x.shape[1])
    counts = []
    for y in fields(x):
        n, a = by_article(y, cluster)
        counts.append(a)
    h = x <= 8
    b = h[BASE]
    return dict(n=n, values=np.stack(counts), added=(h & ~b).sum(1), lost=(~h & b).sum(1))


def groups():
    start = len(OLD)
    ids = np.arange(start, len(NAMES))
    modern = np.array(["_residual_" in s for s in EXTRA])
    return {
        "focus": ids[[s.startswith(PANELS["focus"]) for s in EXTRA]],
        "residual": ids[modern],
        "direct": ids[~modern],
    }


def choose(data):
    sums = data["values"].sum(2)
    rows = []
    for k, p in groups().items():
        i = min(p, key=lambda j: (*list(-sums[3::-1, j]), NAMES[j]))
        rows.append(
            dict(
                group=k,
                index=i,
                name=NAMES[i],
                eligible=len(p),
                **dict(zip(METRICS[:4], sums[:4, i].astype(int), strict=True)),
            )
        )
    return rows


def competitors(chosen):
    g = groups()
    idx = {r["group"]: int(r["index"]) for r in chosen}
    check(list(g) == list(idx) and all(j in g[k] for k, j in idx.items()))
    check([r["name"] for r in chosen] == [NAMES[j] for j in idx.values()])
    j = idx["focus"]
    other = [i for i in range(len(NAMES)) if i != j]
    same = NAMES[j].replace("_residual_", "_direct_")
    plain = g["direct"].tolist()
    old6 = [i for i, p in enumerate(MENU) if p.depth == 6]
    return j, dict(
        ordinary_choice=[idx["direct"]],
        residual_choice=[idx["residual"]],
        matched=[NAMES.index(same)],
        prior=[BASE],
        hybrid=[OLD.index("past_hybrid")],
        sparse=[OLD.index("past_bm")],
        original=[OLD.index("d06_idf_time_both_3_0.72")],
        direct_pool=[a for a in plain if NAMES[a].startswith("idf_")],
        all_ordinary=plain,
        old6=old6,
        earlier=list(range(len(OLD))),
        all_direct=list(range(len(OLD))) + plain,
        all_other=other,
    )


def summaries(data, panel):
    scores = data["values"].sum(2)
    n = int(data["n"].sum())
    check(data["values"].shape == (7, len(NAMES), 48))
    check(
        (scores[:6] >= 0).all()
        and (np.diff(scores[:6], axis=0) >= 0).all()
        and (scores <= n + 1e-8).all()
    )
    old = scores[3, BASE]
    for i, name in enumerate(NAMES):
        a, b = int(data["added"][i]), int(data["lost"][i])
        h = int(scores[3, i])
        check(old + a - b == h and a >= 0 and b >= 0 and old + a <= n)
        yield dict(
            panel=panel,
            name=name,
            n=n,
            hits=h,
            **dict(zip(METRICS, 100 * scores[:, i] / n, strict=True)),
            added=a,
            lost=b,
            strict_room=h - STRICT if panel == "queue" else "",
            slack_room=h - SLACK if panel == "queue" else "",
        )


def compare(data, panel, chosen, draws=10000):
    i, rivals = competitors(chosen)
    w = np.vstack(
        [np.ones(48), np.random.default_rng(SEED).multinomial(48, np.full(48, 1 / 48), size=draws)]
    )
    den = w @ data["n"]
    check((den > 0).all())
    for k, v in zip(METRICS, data["values"], strict=True):
        measured = 100 * (w @ v.T) / den[:, None]
        a = measured[:, i]
        for tag, group in rivals.items():
            first = group[np.argmax(measured[0, group])]
            b = np.max(measured[:, group], axis=1)
            gap = a - b
            lo, hi = np.percentile(gap[1:], [2.5, 97.5])
            yield dict(
                panel=panel,
                metric=k,
                against=tag,
                name=NAMES[i],
                rival=NAMES[first],
                eligible=len(group),
                n=int(den[0]),
                mine=a[0],
                best=b[0],
                delta=gap[0],
                lo=lo,
                hi=hi,
                positive=(gap[1:] > 0).sum(),
                ties=(gap[1:] == 0).sum(),
                draws=draws,
                seed=SEED,
            )
