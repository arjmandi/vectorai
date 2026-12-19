"""Frozen choices for reading the order of evidence. No evaluation labels."""

from dataclasses import dataclass

from .clover import Policy
from .guten import check
from .lavender import KEYS
from .lilac import structure
from .myrtle import labels
from .palmetto import BLENDS, FORMS

ENGLISH = ("ordinary", "grouped", "exchange", "localized", "moved")
COLUMNS = (
    *(f"previous_{k}" for k in KEYS),
    *(f"english_{k}" for k in ENGLISH),
    "earlier_mean",
    "english_mean",
    "all_mean",
)
RIDGE = (0.1, 1.0, 10.0, 100.0)
LOGIT = (0.1, 1.0, 10.0)
KERNEL = (0.001, 0.01, 0.1, 1.0)
TREES = (32, 96)
FAMILIES = (*FORMS, "quadratic", "untrained", "direct", "area_ordinary")


@dataclass(frozen=True)
class Spec:
    blend: str
    form: str
    kind: str
    level: float

    @property
    def tag(self):
        return f"{self.blend}_{self.form}_{self.kind}_{self.level:g}"

    def eligible(self, k):
        if k == "direct":
            return self.form != "area"
        if k == "area_ordinary":
            return self.form == "area" and self.kind not in ("joint", "shuffle")
        check(k in FAMILIES)
        return self.form == k

    def matched(self, form):
        check(self.form == "area" and form in FORMS)
        return Spec(self.blend, form, self.kind, self.level)


def fitted():
    for blend in BLENDS:
        for form in FORMS:
            for a in RIDGE:
                yield Spec(blend, form, "ridge", a)
            for a in LOGIT:
                for kind in ("logit", "joint", "shuffle"):
                    yield Spec(blend, form, kind, a)
            for rounds in TREES:
                yield Spec(blend, form, "tree", rounds)
        for a in KERNEL:
            yield Spec(blend, "quadratic", "kernel", a)


MENU = (*(Spec("fixed", "untrained", k, 0) for k in COLUMNS), *fitted())


def policies():
    check(len(MENU) == len(set(MENU)) == 232)
    # paid refers to upstream streams present, not elapsed time or independent network calls.
    return [
        Policy(
            "palmetto",
            s.tag,
            s.form,
            s.blend,
            s.kind,
            11,
            int(s.form not in ("current", "untrained")),
            int(s.kind == "joint"),
            i,
        )
        for i, s in enumerate(MENU)
    ]


def selection(raw, votes):
    n = len(raw)
    check(votes.shape == (n, 4, len(MENU)) and votes.min() >= 0 and votes.max() < 3)
    hit = votes[:, 1:] == labels(raw)[:, None, None]
    groups = structure(raw)
    count = sum(hit[list(g.values())].all(0).astype("i") for g in groups.values())
    individual = hit.sum((0, 1))
    top = count[:, [s.eligible("direct") for s in MENU]].max(1)
    records = []
    for j, s in enumerate(MENU):
        records.append(
            dict(
                name=s.tag,
                index=j,
                blend=s.blend,
                form=s.form,
                kind=s.kind,
                level=s.level,
                worst=int((count[:, j] - top).min()),
                total=int(count[:, j].sum()),
                answers=int(individual[j]),
                short=int(count[0, j]),
                middle=int(count[1, j]),
                long=int(count[2, j]),
            )
        )
    picks = []
    for k in FAMILIES:
        pool = [j for j, s in enumerate(MENU) if s.eligible(k)]

        def criterion(j):
            return (*(records[j][m] for m in ("worst", "total", "answers")), -j)

        j = max(pool, key=criterion)
        picks.append(
            dict(
                group=k,
                size=len(pool),
                **records[j],
                n=n,
                groups=len(groups),
                max48=int(top[0]),
                max112=int(top[1]),
                max224=int(top[2]),
            )
        )
    return records, picks


def chosen(picks):
    active = {x["group"]: int(x["index"]) for x in picks}
    check(tuple(active) == FAMILIES)
    for k, r in zip(FAMILIES, picks, strict=True):
        j = active[k]
        check(0 <= j < len(MENU) and MENU[j].eligible(k) and r["name"] == MENU[j].tag)
    return active
