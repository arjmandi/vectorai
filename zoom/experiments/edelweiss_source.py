"""Replay frozen classifiers in their original coordinates and prove identical winners."""

from hashlib import sha256

import numpy as np

from src.guten import check
from src.jonquil import Inputs
from src.lavender import ADAPTERS, HOME, KEYS, compress, reopen
from src.lavender_fit import Supervision, affine, features, folds, normalized, optimum
from src.sumac_data import table
from src.tulip import digest
from src.velocity_store import check_seals

from .jonquil_read import read
from .lilac_inputs import dataset


def ensembles(part):
    check_seals(
        "LAVENDER-FIT-CORE",
        "LAVENDER-FIT-CODE",
        "LAVENDER-DEV-VOTES",
        "LAVENDER-" + part.upper() + "-VOTES",
    )
    prior = dataset("dev")
    f = folds(prior)
    train = reopen("dev")
    query = train if part == "dev" else reopen("test")
    path = HOME / (part + "-votes.npz")
    check(digest(path) == table("lavender_" + part + "_votes")[0]["sha"])
    with np.load(path) as a:
        votes = a["votes"]
        names = a["labels"].tolist()
    targets = {
        r["name"]: "blend_" + r["group"]
        for r in table("lavender_dev_choice")
        if r["group"] in ("joint", "direct")
    }
    check(len(targets) == 2)
    result = {k: np.full((*votes.shape[:2], 3), np.nan) for k in targets}
    for rec in table("lavender_" + part + "_fit"):
        tag = rec["tag"]
        if tag not in result:
            continue
        j = int(rec["fold"])
        fit = np.flatnonzero(f != j)
        test = np.flatnonzero(f == j) if j >= 0 else np.arange(len(votes))
        form, kind, penalty, credit = tag.split("_")
        x = features(train, form)[fit, 1:]
        z = features(query, form)[test]
        target = Supervision.make([prior[i] for i in fit])
        v = x.reshape(-1, x.shape[-1])
        a, b = normalized(v)
        xx = affine(v, a, b)
        rho = int(penalty) / 100
        base = optimum(xx, target, np.zeros(3 * xx.shape[1]), "log", 0.0, rho)
        q = optimum(xx, target, base.x, kind, int(credit) / 10, rho)
        check(sha256(np.r_[a, b, q.x].tobytes()).hexdigest() == rec["sha"])
        y = affine(z.reshape(-1, z.shape[-1]), a, b) @ q.x.reshape(-1, 3)
        check(np.isnan(result[tag][test]).all())
        result[tag][test] = y.reshape(len(test), 4, 3)
    for k, v in result.items():
        check(np.isfinite(v).all() and np.array_equal(v.argmax(-1), votes[:, :, names.index(k)]))
        yield targets[k], v


def readers(part):
    check(part in ("dev", "test"))
    check_seals(
        "JONQUIL-READ-CODE",
        "JONQUIL-" + part.upper() + "-GRADED",
        "LAVENDER-CORE",
        "LAVENDER-DEV-SCORES",
        "LILAC-INPUTS",
        "LILAC-INPUT-CODE",
    )
    p = Inputs.load(part)
    for m in ADAPTERS:
        v = read(part, m, p)
        for i, k in enumerate(("earlier", "group")):
            yield k + "_" + m, v[:, i].astype("d")
    cube = compress(reopen(part))
    for j, k in enumerate(KEYS):
        if j >= 2:
            yield "large_" + k, cube[:, :, j]
    yield from ensembles(part)
