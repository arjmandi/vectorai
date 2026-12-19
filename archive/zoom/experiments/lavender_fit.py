"""Separate passage folds. Lock selections before predicting any new test decision."""

import sys
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.lavender import HOME, reopen
from src.lavender_fit import (
    FOLDS,
    FORMS,
    SINGLE,
    Supervision,
    features,
    folds,
    keep,
    policy,
    predict,
)
from src.lilac import structure
from src.myrtle import labels
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset


def archive(part):
    check_seals("LAVENDER-" + part.upper() + "-VOTES")
    (r,) = table("lavender_" + part + "_votes")
    f = HOME / (part + "-votes.npz")
    check(digest(f) == r["sha"])
    with np.load(f) as z:
        a = z["labels"]
        v = z["votes"]
    check(v.shape == (int(r["n"]), 4, len(a)) and v.max() <= 2 and v.min() >= 0)
    ps = [policy(str(k), False) for k in a] + [policy(str(k), True) for k in a]
    return ps, np.concatenate([v, keep(v, reopen(part)["words"])], axis=2)


def choice(raw, votes, tags):
    hit = votes[:, 1:] == labels(raw)[:, None, None]
    groups = structure(raw)
    all_ok = np.stack([hit[list(g.values())].all(0) for g in groups.values()])
    count = all_ok.sum(0)
    total = hit.sum((0, 1))
    out = []
    ps = [policy(t) for t in tags]

    def take(name, allowed):
        ix = [i for i, p in enumerate(ps) if allowed(p)]
        j = max(
            ix, key=lambda i: (int(count[:, i].sum()), int(count[:, i].min()), int(total[i]), -i)
        )
        out.append(
            dict(
                group=name,
                pool=len(ix),
                index=j,
                name=tags[j],
                individual=total[j],
                short=count[0, j],
                middle=count[1, j],
                long=count[2, j],
                groups=len(groups),
            )
        )

    take("joint", lambda p: p.kind == "joint")
    take("direct", lambda p: p.family not in SINGLE and p.kind not in ("joint", "shuffle"))
    take("single", lambda p: p.family in SINGLE)
    take("shuffle", lambda p: p.kind == "shuffle")
    for f in FORMS:
        take("form_" + f, lambda p, f=f: p.family == f)
    return out


def prepared(part, train, fold, form):
    a = features(train, form)
    if part == "dev":
        return a, a, range(FOLDS), len(fold)
    test = reopen("test")
    b = features(test, form)
    check(np.array_equal(train["tags"], test["tags"]))
    return a, b, [-1], len(b)


def run(part, action):
    check(part in ("dev", "test") and action in ("export", "verify"))
    core = ("PLAN", "CORE", "INPUT-CODE", "FIT-PLAN", "FIT-CORE", "FIT-CODE", "DEV-SCORES")
    check_seals(*["LAVENDER-" + k for k in core], "LILAC-INPUTS", "LILAC-INPUT-CODE")
    if part == "test":
        check_seals("LAVENDER-DEV-VOTES", "LAVENDER-TEST-SCORES")
    if action == "verify":
        check_seals("LAVENDER-" + part.upper() + "-VOTES")
    raw = dataset("dev")
    fold = folds(raw)
    train = reopen("dev")
    word = train["words"] if part == "dev" else reopen("test")["words"]
    complete = []
    tags = []
    models = []
    for form in FORMS:
        started = clock()
        x, z, width, n = prepared(part, train, fold, form)
        issued = np.zeros(n, "i")
        packed = None
        order = None
        for j in width:
            fit = np.flatnonzero(fold != j)
            test = np.arange(n) if j < 0 else np.flatnonzero(fold == j)
            train_inputs = x[fit, 1:].reshape(-1, x.shape[-1])
            target = Supervision.make([raw[i] for i in fit])
            rows = []
            names = []
            for tag, v, h, r in predict(train_inputs, target, z[test], form):
                rows.append(v)
                names.append(tag)
                models.append(
                    dict(
                        part=part,
                        fold=j,
                        tag=tag,
                        exposures=len(train_inputs),
                        passages=len({raw[i]["PassageID"] for i in fit}),
                        predictions=len(v),
                        dimensions=train_inputs.shape[1],
                        steps=int(r.nit) if r else -1,
                        converged=int(r.success) if r else -1,
                        loss=float(r.fun) if r else 0.0,
                        residual=float(np.abs(r.jac).max()) if r else 0.0,
                        sha=h,
                    )
                )
            if packed is None:
                packed = np.full((n, 4, len(rows)), -1, dtype="i1")
                order = names
            check(order == names and (issued[test] == 0).all())
            packed[test] = np.stack(rows, axis=2)
            issued[test] += 1
            print(part, form, j, len(rows), len(test), round(clock() - started, 2), flush=True)
        check((issued == 1).all() and (packed >= 0).all() and packed.max() < 3)
        check((np.diff(packed, axis=1)[np.diff(word, axis=1) == 0] == 0).all())
        complete.append(packed)
        tags += order
    votes = np.concatenate(complete, axis=2)
    check(len(set(tags)) == len(tags) == 180)
    f = HOME / (part + "-votes.npz")
    check(action == "export" or f.exists())
    sha = save(f, dict(votes=votes, labels=np.array(tags)))
    inventory = [dict(part=part, n=len(word), methods=len(tags), measurements=votes.size, sha=sha)]
    reports = [("votes", inventory), ("fit", models)]
    if part == "dev":
        reports.append(("choice", choice(raw, votes, tags)))
    else:
        (earlier,) = table("lavender_dev_votes")
        with np.load(HOME / "dev-votes.npz") as file:
            check(np.array_equal(tags, file["labels"]) and int(earlier["methods"]) == len(tags))
    for k, item in reports:
        name = "lavender_" + part + "_" + k
        if action == "export":
            write(name, item)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in item])
        print("verified", part, action, k, len(item), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
