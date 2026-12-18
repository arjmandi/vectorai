"""Reproduce the two sets of 36 direct models. Only training and development labels."""

import sys
from fractions import Fraction

import numpy as np

from src.calendula import ADJUST, Margins, cases, select
from src.data import CACHE
from src.guten import check
from src.hibiscus_fit import matrices, menu, predict
from src.lavender_fit import FOLDS, Supervision, folds
from src.lilac import structure
from src.myrtle import labels
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .hibiscus_fit import data, predictions
from .lilac_inputs import dataset


def ids():
    return [
        i for i, t in enumerate(menu()) if t.accepts("direct") and t.form in ("previous", "current")
    ]


def names():
    items = menu()
    return [items[j].tag for j in ids()]


def path():
    return CACHE / "hibiscus" / "calendula.npz"


def scores(part):
    check(part in ("dev", "test"))
    rows = dataset("dev")
    f = folds(rows)
    source = data("archive", "dev")
    query = source if part == "dev" else data("archive", part)
    original = predictions("archive", part)["votes"]
    logs = {(int(q["fold"]), q["tag"]): q for q in table(f"hibiscus_archive_{part}_fit")}
    index = ids()
    selected = names()
    check(len(index) == len(set(selected)) == 72)
    s = np.full((len(original), 4, len(index), 3), np.nan)
    for form in ("current", "previous"):
        a = matrices(source, form)
        b = a if part == "dev" else matrices(query, form)
        for h in range(FOLDS) if part == "dev" else [-1]:
            test = np.flatnonzero(f == h) if h >= 0 else np.arange(len(original))
            train = np.flatnonzero(f != h)
            y = Supervision.make([rows[i] for i in train])
            x = tuple(v[train, 1:] for v in a)
            sample = tuple(v[test] for v in b)
            for spec, z, meta in predict(x, y, sample, form):
                key = spec.tag
                if key not in selected:
                    continue
                check(all(str(v) == logs[h, key][k] for k, v in meta.items()))
                j = selected.index(key)
                check(np.isnan(s[test, :, j]).all())
                s[test, :, j] = z
    check(np.isfinite(s).all() and np.array_equal(s.argmax(-1), original[:, :, index]))
    return s


def fit():
    records = {k: dataset(k) for k in ("dev", "train")}
    profiles = []
    for part, raw in records.items():
        y = labels(raw)
        g = list(structure(raw).values())
        unknown = [q for q in g if 2 in y[list(q.values())] and -1 not in y[list(q.values())]]
        profiles.append(
            dict(
                part=part,
                n=len(y),
                groups=len(g),
                unknown_groups=len(unknown),
                **dict(
                    zip(
                        ("outside", "yes", "no", "unknown"),
                        map(int, np.bincount(y + 1, minlength=4)),
                        strict=True,
                    )
                ),
            )
        )
    raw = records["dev"]
    targets = [(q["unknown"], q["n"]) for q in profiles]
    y, units = cases(raw)
    policies = menu()
    prior = predictions("archive", "dev")["votes"][:, 1:, [t.accepts("direct") for t in policies]]
    leader = (prior == y[:, None, None])[units["groups"]].all(1).sum(0).max(1)
    z = scores("dev")
    options = []
    for j, key in enumerate(names()):
        margin = Margins.make(z[:, :, j])
        result = select(margin, y, units["groups"], targets)
        for r in result:
            counts = [r[k] for k in ("short", "middle", "long")]
            options.append(
                dict(index=j, method=key, worst=int((np.array(counts) - leader).min()), **r)
            )

    def criterion(q):
        return q["worst"], q["total"], q["individual"], -q["index"]

    picked = []
    for family in ("previous", "current"):
        tests = [
            r for r in options if r["policy"] == "worst" and r["method"].startswith(family + "_")
        ]
        check(len(tests) == 36)
        picked.append(dict(family=family, **max(tests, key=criterion)))
    return dict(prevalence=profiles, offsets=options, choice=picked)


def read():
    check_seals("CALENDULA-PREDICTIONS")
    (r,) = table("calendula_predictions")
    check(digest(path()) == r["sha"])
    with np.load(path()) as f:
        d = dict(f)
    check(list(d["names"]) == names() and list(d["adjust"]) == list(ADJUST))
    return d


def test(act):
    check_seals("CALENDULA-SELECTED")
    z = scores("test")
    settings = table("calendula_offsets")
    q = z[:, :1]
    margins = Margins.make
    notes = []
    decisions = np.empty((len(z), 4, len(names()), len(ADJUST)), "u1")
    for j, name in enumerate(names()):
        s = margins(z[:, :, j])
        blank = Margins.make(np.repeat(q[:, :, j], 4, axis=1))
        for i, k in enumerate(ADJUST):
            r = settings[j * len(ADJUST) + i]
            check(int(r["index"]) == j and r["method"] == name and r["policy"] == k)
            b = Fraction(r["offset"])
            at = s.cut(b)
            decisions[:, 1:, j, i] = s.predictions(at)
            decisions[:, 0, j, i] = blank.predictions(blank.cut(b))[:, 0]
            notes.append(
                dict(
                    index=j,
                    method=name,
                    policy=k,
                    rank=at,
                    points=s.size,
                    unknown=int((decisions[:, 1:, j, i] == 2).sum()),
                )
            )
    check(np.array_equal(z.argmax(-1), decisions[:, :, :, 0]))
    same = np.diff(data("archive", "test")["words"], axis=1) == 0
    check((np.diff(decisions.astype("i"), axis=1)[same] == 0).all())
    check(path().exists() or act == "export")
    sha = save(
        path(), dict(scores=z, votes=decisions, names=np.array(names()), adjust=np.array(ADJUST))
    )
    return dict(
        predictions=[dict(n=len(z), models=len(names()), policies=len(notes), sha=sha)], issue=notes
    )


def execute(act):
    check(act in ("fit", "repeat", "export", "verify"))
    check_seals(
        "CALENDULA-PLAN",
        "CALENDULA-CORE",
        "CALENDULA-FIT-CODE",
        "HIBISCUS-FIT-CODE",
        "HIBISCUS-CORE",
        "HIBISCUS-ARCHIVE-DEV-VOTES",
    )
    if act == "repeat":
        check_seals("CALENDULA-SELECTED")
    if act == "verify":
        check_seals("CALENDULA-PREDICTIONS")
    data = fit() if act in ("fit", "repeat") else test(act)
    for k, rows in data.items():
        key = "calendula_" + k
        if act in ("fit", "export"):
            write(key, rows)
        check(table(key) == [{k: str(v) for k, v in r.items()} for r in rows])
        print(act, key, len(rows), flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
