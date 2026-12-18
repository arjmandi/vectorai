"""Frozen feature families. Labels are only used by selection on grouped development folds."""

from dataclasses import dataclass, replace

from .clover import Policy
from .guten import check
from .lilac import structure
from .myrtle import labels
from .palmetto_options import LOGIT, RIDGE, TREES

STREAMS = ("one", "many")
BLOCKS = ("single", "edges", "unordered", "levels", "means", "sizes", "raw")
DIRECT = ("history", "geometry", *BLOCKS, "together")
FORMS = (*DIRECT, "signed", "energy", "shortcut", "substitute")
FIT = (
    *(("ridge", v) for v in RIDGE),
    *((k, v) for v in LOGIT for k in ("logit", "joint", "shuffle")),
    *(("tree", v) for v in TREES),
)
FAMILIES = (
    *(s + "_" + f for s in STREAMS for f in (*DIRECT, "signed", "energy", "shortcut", "direct")),
    "direct",
)
COUPLED = (*(s + "_substitute" for s in STREAMS),)
MAIN = "many_energy"


@dataclass(frozen=True)
class Spec:
    base: str
    form: str
    kind: str
    level: float

    @property
    def tag(self):
        return f"{self.base}_{self.form}_{self.kind}_{self.level:g}"

    def eligible(self, k):
        if k == "direct":
            return self.form in DIRECT
        name, form = k.split("_", 1)
        return self.base == name and (
            self.form in DIRECT if form == "direct" else self.form == form
        )

    def alternative(self, form):
        check(form in FORMS)
        return replace(self, form=form)

    @property
    def cost(self):
        if self.form in ("history", "geometry"):
            return "standard"
        if self.form in ("single", "edges", "shortcut", "substitute"):
            return "small_history"
        return "full"


MENU = tuple(Spec(s, f, k, v) for s in STREAMS for f in FORMS for k, v in FIT)
ORDER = {s: j for j, s in enumerate(MENU)}


def policies():
    check(len(ORDER) == len(MENU) == 420)
    # Paid counts upstream columns. Prices of the many subset evaluations are separate.
    return [
        Policy(
            "lantana",
            s.tag,
            s.form,
            s.base,
            s.kind,
            1 if s.base == "one" else 11,
            1,
            int(s.kind == "joint"),
            i,
        )
        for i, s in enumerate(MENU)
    ]


def relative_choice(count, individual, n, groups):
    check(count.shape == (3, len(MENU)) and individual.shape == (len(MENU),))
    choices = [i for i, s in enumerate(MENU) if s.eligible("direct")]
    check(len(choices) == 300)
    top = count[:, choices].max(1)
    records = [
        dict(
            name=s.tag,
            index=i,
            streams=s.base,
            form=s.form,
            kind=s.kind,
            level=s.level,
            cost=s.cost,
            worst=int((count[:, i] - top).min()),
            total=int(count[:, i].sum()),
            answers=int(individual[i]),
            short=int(count[0, i]),
            middle=int(count[1, i]),
            long=int(count[2, i]),
        )
        for i, s in enumerate(MENU)
    ]

    def criterion(j):
        return (*(records[j][m] for m in ("worst", "total", "answers")), -j)

    picks = []
    ids = {}
    for k in (*FAMILIES, *COUPLED):
        pool = [j for j, s in enumerate(MENU) if s.eligible(k)]
        if k in COUPLED:
            j = ORDER[MENU[ids[k.split("_")[0] + "_energy"]].alternative("substitute")]
        else:
            j = max(pool, key=criterion)
        check(j in pool)
        ids[k] = j
        picks.append(
            dict(
                group=k,
                size=len(pool),
                coupled=int(k in COUPLED),
                **records[j],
                n=n,
                groups=groups,
                max48=int(top[0]),
                max112=int(top[1]),
                max224=int(top[2]),
            )
        )
    return records, picks


def chosen(picks):
    active = {x["group"]: int(x["index"]) for x in picks}
    check(tuple(active) == (*FAMILIES, *COUPLED))
    for k, r in zip(active, picks, strict=True):
        j = active[k]
        check(0 <= j < len(MENU) and MENU[j].eligible(k) and r["name"] == MENU[j].tag)
        if k in COUPLED:
            check(MENU[j].alternative("energy") == MENU[active[k.split("_")[0] + "_energy"]])
    return active


def selection(raw, votes):
    n = len(raw)
    check(votes.shape == (n, 4, len(MENU)) and votes.min() >= 0 and votes.max() < 3)
    hit = votes[:, 1:] == labels(raw)[:, None, None]
    groups = structure(raw)
    count = sum(hit[list(g.values())].all(0).astype("i") for g in groups.values())
    return relative_choice(count, hit.sum((0, 1)), n, len(groups))
