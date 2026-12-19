"""Choose thresholds on development, issue each answer at a single observation."""

from dataclasses import dataclass

import numpy as np

from .begonia_fit import Fit, menu
from .calendula import best
from .clover import Policy
from .guten import check

SOURCES = {
    "history": "previous_100_shuffle_single_2",
    "current": "current_100_ordinary_single_2",
    "leader112": "previous_10_shuffle_single_2",
    "leader224": "previous_1_ordinary_single_2",
}
MODES = ("zero", "free", "ten", "quarter")
DIRECT = ("binary", "ternary", "pair", "two", "three")


@dataclass(frozen=True)
class Offer:
    fit: Fit
    source: str

    @property
    def tag(self):
        return f"{self.fit.tag}_{self.source}"

    def price(self):
        # Maximum reads on a path, sharing a model only on identical views.
        history = self.source in ("history", "leader112", "leader224")
        full = self.fit.form == "full"
        qwen = 4 if full or history else 2
        adapters = 0 if self.source == "own" else 8 if history else 4
        prompts = 28 if full else 0
        return qwen, adapters, prompts

    def policy(self, mode):
        check(mode in MODES)
        return Policy(
            "begonia",
            self.tag + "_" + mode,
            self.fit.form,
            self.source,
            self.fit.method,
            sum(self.price()),
        )


def options(m):
    return [Offer(m, k) for k in (*SOURCES, *(("own",) if m.width == 3 else ()))]


def requests():
    return [q for m in menu() for q in options(m)]


def policies():
    return [q.policy(k) for q in requests() for k in MODES]


def compare(s, source):
    """External b is supplied by a frozen binary decoder. An internal b uses the same logits."""
    check(s.ndim == 3 and s.shape[1] == 4)
    if source is None:
        check(s.shape[2] == 3)
        source = s
    b = source[:, :, :2].argmax(2)
    if s.shape[2] == 1:
        margin = s[:, :, 0]
    else:
        selected = np.take_along_axis(s, b[..., None], axis=-1)[:, :, 0]
        margin = selected if s.shape[2] == 2 else s[:, :, 2] - selected
    # Embed the binary choice in the first two places, so that a tie
    # with the third place is deterministically retained as binary.
    z = np.stack([-b, b - 1, margin], axis=-1)
    check(np.array_equal(z.argmax(2), np.where(margin > 0, 2, b)) and np.isfinite(z).all())
    return z


def thresholds(m, y, groups, leader):
    raw = m.intervals(y)
    group = raw.gather(groups)
    count = group.tally()
    gap = (count - leader).min(1)
    total = count.sum(1)
    hits = raw.tally().sum(1)
    withholds = np.r_[0, np.bincount(m.rank.ravel(), minlength=m.size - 1).cumsum()]
    right = np.r_[0, np.bincount(m.rank[y == 2].ravel(), minlength=m.size - 1).cumsum()]
    denom = 3 * int((y == 2).sum())
    criteria = (gap, total, hits, -withholds)
    idx = [m.zero] + [best(100 * right >= k * denom, *criteria) for k in (0, 10, 25)]
    output = []
    for mode, i in zip(MODES, idx, strict=True):
        t = -m.choose(i)
        check(m.cut(-t) == i and np.array_equal(group.correct(i).sum(0), count[i]))
        p = m.predictions(i)
        check((p == 2).sum() == withholds[i] and (p[y == 2] == 2).sum() == right[i])
        check((p == y[:, None]).sum() == hits[i])
        output.append(
            dict(
                mode=mode,
                threshold=str(t),
                rank=i,
                cuts=m.size,
                minimum=int(gap[i]),
                short=int(count[i, 0]),
                middle=int(count[i, 1]),
                long=int(count[i, 2]),
                groups=int(total[i]),
                individual=int(hits[i]),
                overrides=int(withholds[i]),
                recovered=int(right[i]),
                unknown=denom,
            )
        )
    return output


def issue(m, q, threshold):
    p = m.predictions(m.cut(-threshold))
    first = q.predictions(q.cut(-threshold))[:, 0]
    return np.column_stack((first, p)).astype("u1")


def choices(rows):
    menu = [(q, k) for q in requests() for k in MODES]
    check(
        len(rows) == len(menu) == 720
        and all(r["name"] == q.policy(k).name for r, (q, k) in zip(rows, menu, strict=True))
    )

    def better(i):
        d = rows[i]
        return int(d["minimum"]), int(d["groups"]), int(d["individual"]), -int(d["overrides"]), -i

    def pick(label, test):
        ids = [i for i, (q, k) in enumerate(menu) if test(q, k)]
        ix = max(ids, key=better)
        return dict(target=label, n=len(ids), index=ix, **rows[ix])

    def select(label, methods, mode="ten", source="history"):
        return pick(
            label, lambda q, k: k == mode and q.source == source and q.fit.method in methods
        )

    primary = select("primary", ["group"])
    chosen, adjust = menu[primary["index"]]
    result = [
        primary,
        select("free", ["group"], "free"),
        select("quarter", ["group"], "quarter"),
        select("zero", ["group"], "zero"),
        select("direct", DIRECT),
        *[select(k, [k]) for k in (*DIRECT, "shuffle")],
        select("current", ["group"], source="current"),
        pick(
            "current_only",
            lambda q, k: (
                k == "ten"
                and q.source == "current"
                and q.fit.method == "group"
                and q.fit.form != "full"
            ),
        ),
        pick("own", lambda q, k: q.source == "own" and k == "zero"),
        pick("own_ten", lambda q, k: q.source == "own" and k == "ten"),
        pick(
            "direct_all",
            lambda q, k: q.source in ("current", "history", "own") and q.fit.method in DIRECT,
        ),
    ]
    for method in ("pair", "binary", "ternary", "shuffle"):
        m = Fit(method, chosen.fit.setting, chosen.fit.form)
        result.append(
            pick(
                "matched_" + method,
                lambda q, k, t=m: q.fit == t and k == adjust and q.source == chosen.source,
            )
        )
    check(primary["n"] == 6 and len(result) == len({t["target"] for t in result}))
    return result
