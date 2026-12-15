"""Summary forecasts from the edition only. No human summaries during compilation."""

import re
from collections import Counter

import numpy as np
from scipy.sparse import coo_matrix

LEX = re.compile("[a-zA-Z0-9]+")
STOP = set(
    """
Mr a about after again all always am an and any are as asked at away be been before being
believe but by can come could day did do does down during each even ever every everything
for from get go good had has have he her here herself him himself his how i if in into is
it its know later like little long made make man may me men might mine more mr much must
my myself never no not nothing now of oh old on once one only or other ought our out over
own said saw see seem seen shall she should so some still such take tell than that the
their them then there therefore these they think this though through time to too two under
up upon us very was we well went were what when where which while who whom whose why will
with would yes yet you your yours
""".split()
)
GROUPS = [
    set(row.split())
    for row in [
        "he her herself him himself his she their theirs them they",
        "i me mine my myself our ours us we",
        "thee thine thou thy ye you your yours yourself",
        "answered asked began continued cried exclaimed replied returned said says spoke tell",
        "cannot despite except neither never no not unless until without",
        "although as because but for however instead only since so therefore though yet",
        "after again already before eventually finally first last later meanwhile now soon suddenly then",
        "agrees arrived arrives asks attacks becomes commands death decided decides dies discovers enters falls finds forces gives goes killed kills learns leaves left makes marries meets offers plans promises proposes refuses saves sends takes tells wants went",
        "brother captain cousin daughter death doctor duke family father friend friends husband king lady life love lover marriage marry mother prince queen servant sister son uncle wife",
        "don dr lady lord m madame mademoiselle miss mr mrs ms sir",
        "asks does finds gets gives goes has is kills leaves lives loves meets tells walks wants",
        "can could if may might must ought shall should will would",
    ]
]
BANK = {w: tuple(i for i, s in enumerate(GROUPS) if w in s) for w in set.union(*GROUPS)}


def counts(rows, tags):
    return Counter(t for terms in rows for t in terms if not tags or t not in STOP)


def normalized(rows):
    return [[w.lower() for w in LEX.findall(s)] for s in rows]


def content(words):
    return len(words) > 2 and words not in STOP


def incidence(rows, roles):
    """Sparse sentence-to-term matrix. A column with a repeated proper name has extra weight."""
    index = {}
    x = []
    y = []
    val = []
    for i, words in enumerate(rows):
        for w, n in Counter(t for t in words if content(t)).items():
            x.append(i)
            y.append(index.setdefault(w, len(index)))
            val.append((1 + 0.6 * (w in roles)) * np.sqrt(n))
    w = coo_matrix((np.array(val, "f"), (x, y)), shape=(len(rows), len(index))).tocsr()
    w.sort_indices()
    return w


def diffuse(w, local, x, alpha=0.72, iterations=25):
    """Symmetric term-star interactions, temporal conductance and a positive self loop."""
    c = 1.0 / np.maximum(np.asarray(w.sum(0)).ravel(), 1.0)
    d = np.asarray(w.sum(1)).ravel()
    e = np.where(local, 2.0, 0.2).astype("f")
    degree = (d + np.r_[e, 0.0] + np.r_[0.0, e] + 1.0).astype("f")
    wt = w.T.tocsr()

    def move(z):
        f = w @ (c[:, None] * (wt @ z))
        f[1:] += z[:-1] * e[:, None]
        f[:-1] += z[1:] * e[:, None]
        return (f + z) / degree[:, None]

    a = np.asarray(x, "f")
    v = a.copy()
    for _ in range(iterations):
        y = (1 - alpha) * a + alpha * move(v)
        error = np.max(np.abs(y - v))
        v = y
        if error < 0.0004:
            break
    return v, float(error * alpha / (1 - alpha))


def signals(ed):
    raw = ed.units()
    ids = ed.section
    cost = ed.costs
    n = len(ed)
    tokens = [LEX.findall(r) for r in raw]
    words = [[w.lower() for w in a] for a in tokens]
    cnt = counts(words, True)
    capitals = Counter(
        t.lower() for a in tokens for t in a[1:] if t[0].isupper() and content(t.lower())
    )
    roles = {t for t, q in capitals.items() if q >= 2 and q >= 0.25 * cnt[t]}
    by = [counts(words[left:r], True) for left, r, _ in ed.ranges]
    seen = Counter(t for chapter in by for t in chapter)
    first = {}
    for i, w in enumerate(words):
        for t in w:
            first.setdefault(t, i)
    degree = np.array([max(1, len(a)) for a in words], "f")
    peak = 1 + max(cnt.values(), default=1)
    weights = {w: np.log1p(q) / np.log(peak) for w, q in cnt.items()}
    row = []
    col = []
    cuts = np.r_[0, np.cumsum([r - left for left, r, _ in ed.ranges])]
    previous = set()
    for i, terms in enumerate(words):
        k = ids[i]
        left, r = cuts[k : k + 2]
        x = raw[i]
        m = degree[i]
        s = set(terms)
        act = set(t for t in s if content(t))
        names = act & roles
        subj = sum(t in roles for t in terms)
        vals = [weights[t] for t in act]
        charge = [weights[t] for t in names]
        group = [0] * len(GROUPS)
        for t in terms:
            for j in BANK.get(t, ()):
                group[j] += 1
        relative = sum((by[k][t] / cnt[t]) for t in act)
        count = sum(np.log1p(by[k][t]) for t in act)
        mean = sum(vals) / m
        named = sum(charge) / m
        length = cost[i]
        distance = r - left
        row.append(
            [
                length,
                m,
                len(x) / m,
                len(s) / m,
                len(act) / m,
                len(names) / m,
                subj / m,
                float(bool(s & roles)),
                float(bool(terms) and terms[0] in roles),
                float(bool(terms) and terms[-1] in roles),
                max(charge, default=0),
                sum(charge),
                named,
                sum(t in roles and t not in previous for t in act) / m,
                sum(t in previous for t in act) / m,
                sum(first[t] == i for t in act) / m,
                sum(first[t] >= left for t in act) / m,
                sum(cnt[t] < 3 for t in act) / m,
                sum(seen[t] for t in act) / len(by) / m,
                mean,
                max(vals, default=0),
                min(vals, default=0),
                sum(a * a for a in vals) / m,
                relative / m,
                count / m,
                (i + 0.5) / n,
                (i - left + 0.5) / distance,
                i - left,
                r - 1 - i,
                len(by),
                distance,
                n,
                ed.paragraphs[i],
                ed.paragraphs[i - 1] if i else True,
                x.count(",") / m,
                ";" in x,
                "?" in x,
                "!" in x,
                ":" in x,
                "—" in x or "--" in x,
                x.startswith(('"', "“", "'", "‘", "—", "--")),
                any(c in x for c in '"“”'),
                sum(t.isdigit() for t in terms) / m,
                sum(t.isupper() for t in tokens[i]) / m,
                sum(t[0].isupper() for t in tokens[i][1:]) / m,
                sum(t.endswith("ed") for t in terms) / m,
                sum(t.endswith("ing") for t in terms) / m,
                *[v / m for v in group],
                *[float(v > 0) for v in group],
            ]
        )
        col.append(
            (
                mean,
                named,
                subj / m,
                len(act) / m,
                len(names) / m,
                min(length, 80) / 80,
                (i + 0.5) / n,
                (i - left + 0.5) / distance,
                group[0] / m,
                group[3] / m,
                group[7] / m,
                (group[9] + group[8]) / m,
                sum(t in previous for t in act) / m,
                first.get(terms[0], i) / n if terms else 0.0,
                float(x.startswith(('"', "“"))),
            )
        )
        previous = act
    local = ids[1:] == ids[:-1]
    y = np.array(col, "f")
    a = np.vstack([y[:1], y[:-1]])
    b = np.vstack([y[1:], y[-1:]])
    z = np.column_stack([np.asarray(row, "f"), a, b])
    w = incidence(words, roles)
    scaled = np.clip((y - y.mean(0)) / (y.std(0) + 0.002), -4, 4)
    flow, residual = diffuse(w, local, scaled)
    extra = np.column_stack([flow, scaled - flow])
    mass = np.asarray(w.sum(1)).ravel()
    popularity = np.log1p(np.asarray(w.sum(0)).ravel())
    centrality = (w @ popularity) / np.sqrt(mass + 4.0)
    jump = np.asarray(w[1:].multiply(w[:-1]).sum(1)).ravel() / np.sqrt(
        (mass[1:] + 1) * (mass[:-1] + 1)
    )
    return dict(local=z, extra=extra, adj=jump, central=centrality, w=w, residual=residual)
