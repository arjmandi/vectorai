"""Only development labels. Never open an evaluation target while serving a request."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.guten import check
from src.hibiscus_fit import FAMILIES, FORMS, choices, matrices, menu, predict
from src.lavender import reopen
from src.lavender_fit import FOLDS, Supervision, folds
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset


def data(side, part):
    check(side in ("archive", "canonical") and part in ("dev", "test"))
    raw = reopen(part)
    if side == "canonical":
        from src.jonquil import Inputs

        from .edelweiss_device import reopen as fresh
        from .jonquil_read import read

        p = Inputs.load(part)
        tags = list(raw["tags"])
        for mode in ("ordinary", "joint"):
            j = tags.index(mode)
            check(np.array_equal(raw["score"][:, :, j], read(part, mode, p)[:, 0]))
            raw["score"][:, :, j] = fresh(part, mode, p)[:, 0]
    return raw


def key(side, part):
    check(side in ("archive", "canonical") and part in ("dev", "test"))
    return f"hibiscus_{side}_{part}"


def target(side, part):
    return key(side, part).upper().replace("_", "-") + "-VOTES"


def selection(side):
    check_seals(target(side, "dev"))
    result = table(key(side, "dev") + "_picks")
    check([t["group"] for t in result] == list(FAMILIES))
    check(all(menu()[int(t["index"])].tag == t["name"] for t in result))
    return result


def path(side, part):
    return CACHE / "hibiscus" / (key(side, part) + ".npz")


def predictions(side, part):
    check_seals(target(side, part))
    (r,) = table(key(side, part) + "_votes")
    check(digest(path(side, part)) == r["sha"])
    with np.load(path(side, part)) as z:
        a = dict(z)
    check(a["names"].tolist() == [q.tag for q in menu()])
    return a


def execute(side, part, action):
    name = key(side, part)
    check(action in ("export", "verify"))
    check_seals(
        "HIBISCUS-PLAN",
        "HIBISCUS-CORE",
        "HIBISCUS-FIT-CODE",
        "LAVENDER-FIT-CORE",
        "LAVENDER-CORE",
        "LILAC-INPUT-CODE",
    )
    if action == "verify":
        check_seals(target(side, part))
    chosen = [] if part == "dev" else sorted({int(x["index"]) for x in selection(side)})
    raw = dataset("dev")
    source = data(side, "dev")
    query = source if part == "dev" else data(side, "test")
    check(np.array_equal(source["tags"], query["tags"]))
    f = folds(raw)
    n = len(query["words"])
    specs = menu()
    votes = np.full((n, 4, len(specs)), 255, "u1")
    details = np.full((n, 4, len(chosen), 3), np.nan)
    records = []
    start = clock()
    repeated = np.diff(query["words"], axis=1) == 0
    for form in FORMS:
        a = matrices(source, form)
        b = a if part == "dev" else matrices(query, form)
        indices = [j for j, t in enumerate(specs) if t.form == form]
        for j in range(FOLDS) if part == "dev" else [-1]:
            use = np.flatnonzero(f != j)
            test = np.flatnonzero(f == j) if j >= 0 else np.arange(n)
            supervision = Supervision.make([raw[i] for i in use])
            train = tuple(x[use, 1:] for x in a)
            job = tuple(x[test] for x in b)
            for i, (tag, z, meta) in zip(
                indices, predict(train, supervision, job, form), strict=True
            ):
                check(tag == specs[i] and np.isfinite(z).all() and (votes[test, :, i] == 255).all())
                check(max(meta["fit_residual"], meta["offset_residual"]) < 1e-4)
                check((np.abs(np.diff(z, axis=1)[repeated[test]]) < 1e-9).all())
                votes[test, :, i] = z.argmax(-1)
                if i in chosen:
                    details[test, :, chosen.index(i)] = z
                records.append(dict(side=side, part=part, fold=j, **meta))
            print(name, form, j, len(records), round(clock() - start, 3), flush=True)
    check(votes.max() < 3 and np.isfinite(details).all())
    check((np.diff(votes.astype("i"), axis=1)[repeated] == 0).all())
    check(np.array_equal(votes[:, :, chosen], details.argmax(-1)))
    item = path(side, part)
    item.parent.mkdir(exist_ok=True)
    check(action == "export" or item.exists())
    archive = save(
        item,
        dict(
            votes=votes,
            names=np.array([t.tag for t in specs]),
            selected=np.array(chosen, "i"),
            scores=details,
        ),
    )
    result = dict(side=side, part=part, n=n, methods=len(specs), sha=archive)
    out = {"votes": [result], "fit": records}
    if part == "dev":
        out["picks"] = choices(raw, votes)
    for k, rows in out.items():
        tag = name + "_" + k
        if action == "export":
            write(tag, rows)
        check(table(tag) == [{h: str(v) for h, v in t.items()} for t in rows])
    print(side, part, action, len(records), archive, flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
