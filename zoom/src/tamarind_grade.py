"""Grade exact retrieval addresses. Every row pays for the same search depth."""

import numpy as np

from .guten import check
from .tamarind_search import MENU, NAMES, PAST, K

AT = (1, 2, 4, 8, 16, K)
METRICS = (*("at" + str(k) for k in AT), "mrr24")
DRAWS = 10000
SEED = 813775
BASE = NAMES.index("past_prior")
STRICT = 1889
SLACK = 1869


def ranks(y, labels):
    m = len(labels)
    check(y.shape == (len(MENU), m, K))
    out = np.zeros((len(MENU), m), dtype="u1")
    for j, candidates in enumerate(y):
        hit = candidates == labels[:, None]
        check((hit.sum(axis=1) <= 1).all())
        out[j] = np.where(hit.any(1), hit.argmax(1) + 1, K + 1)
    return out


def fields(x):
    check(x.ndim == 2 and x.min() > 0 and x.max() <= K + 1)
    for k in AT:
        yield (x <= k).astype("d")
    yield np.where(x > K, 0.0, 1.0 / x)


def choices():
    return dict(
        focus=[i for i, p in enumerate(MENU) if p.depth == 6 and p.early],
        early=[i for i, p in enumerate(MENU) if p.early],
        direct6=[i for i, p in enumerate(MENU) if not p.early and p.depth == 6],
        direct=[i for i, p in enumerate(MENU) if not p.early],
    )


def select(x):
    raw = np.stack([(x <= k).sum(1) for k in (8, 4, 2, 1)], axis=1)
    check(len(raw) == len(MENU))
    picks = []
    for group, n in choices().items():
        i = min(n, key=lambda j: (*(-raw[j]), NAMES[j]))
        picks.append(
            dict(
                group=group,
                index=i,
                name=NAMES[i],
                eligible=len(n),
                at8=int(raw[i, 0]),
                at4=int(raw[i, 1]),
                at2=int(raw[i, 2]),
                at1=int(raw[i, 3]),
            )
        )
    return picks


def groups(picks):
    q = {r["group"]: int(r["index"]) for r in picks}
    available = choices()
    check(list(q) == list(available))
    check(
        all(
            i in available[name] and NAMES[i] == r["name"]
            for (name, i), r in zip(q.items(), picks, strict=True)
        )
    )
    i = q["focus"]
    d = {k: [a] for k, a in q.items() if k != "focus"}
    d.update({k: [j] for j, k in enumerate(PAST)})
    d.update(
        dict(
            old=list(range(len(PAST))),
            same_depth=available["direct6"],
            without_old=[j for j in available["direct"] if MENU[j].depth >= 0],
            all_direct=available["direct"],
            other_six=[j for j, p in enumerate(MENU) if p.depth == 6 and j != i],
            other=[j for j in range(len(MENU)) if j != i],
        )
    )
    return i, d


def scoreboard(x, label):
    n = x.shape[1]
    check(label in ("full", "queue"))
    queue = label == "queue"
    check(not queue or n == 2048)
    scores = np.column_stack([f.sum(1) for f in fields(x)])
    rows = []
    for i, p in enumerate(MENU):
        a, b = x[i] <= 8, x[BASE] <= 8
        h = int(a.sum())
        rows.append(
            dict(
                panel=label,
                name=p.name,
                depth=p.depth,
                pool=p.pool,
                head=p.head,
                lex=p.lex,
                early=int(p.early),
                n=n,
                **dict(zip(METRICS, (100 * scores[i] / n).tolist(), strict=True)),
                hits=h,
                added=int((a & ~b).sum()),
                lost=int((b & ~a).sum()),
                union=int((a | b).sum()),
                missed=int((~(a | b)).sum()),
                strict_room=h - STRICT if queue else "",
                slack_room=h - SLACK if queue else "",
            )
        )
    return rows


def by_article(x, cluster):
    check(x.ndim == 2 and x.shape[1] == len(cluster))
    check(cluster.dtype.kind == "i" and (cluster >= 0).all() and (cluster < 48).all())
    count = np.bincount(cluster, minlength=48)
    return count, np.array([np.bincount(cluster, weights=v, minlength=48) for v in x])


def contrasts(x, cluster, label, picks, draws=DRAWS):
    focus, against = groups(picks)
    w = np.random.default_rng(SEED).multinomial(48, np.full(48, 1 / 48), size=draws)
    w = np.vstack((np.ones(48), w))
    paired = []
    for metric, a in zip(METRICS, fields(x), strict=True):
        count, sums = by_article(a, cluster)
        denominator = w @ count
        check((denominator > 0).all())
        y = 100 * (w @ sums.T) / denominator[:, None]
        check(np.allclose(y[0], 100 * a.mean(1)))
        mine = y[:, focus]
        for k, rivals in against.items():
            winner = rivals[int(y[0, rivals].argmax())]
            other = y[:, rivals].max(1)
            diff = mine - other
            lo, hi = np.percentile(diff[1:], [2.5, 97.5])
            paired.append(
                dict(
                    panel=label,
                    metric=metric,
                    against=k,
                    name=NAMES[focus],
                    rival=NAMES[winner],
                    n=len(cluster),
                    eligible=len(rivals),
                    mine=mine[0],
                    competitor=other[0],
                    delta=diff[0],
                    lo=lo,
                    hi=hi,
                    positive=int((diff[1:] > 0).sum()),
                    ties=int((diff[1:] == 0).sum()),
                    draws=draws,
                    seed=SEED,
                )
            )
    return paired


def archive(x, cluster):
    records = []
    for a in fields(x):
        count, sums = by_article(a, cluster)
        check(np.allclose(sums.sum(1), a.sum(1)))
        records.append(sums)
    return dict(
        weights=count, scores=np.stack(records), metrics=np.array(METRICS), names=np.array(NAMES)
    )
