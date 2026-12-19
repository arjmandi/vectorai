"""Commit every screen on isolated requests before joining any labels."""

import sys

import numpy as np

from src.catnip_display import NAMES, NESTED, audit, exact
from src.catnip_features import HOME, checksum
from src.guten import check
from src.lilac import signature
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def name(part):
    check(part in ("dev", "test"))
    return HOME / (part + "-views.npz")


def restore(part):
    check_seals("CATNIP-" + part.upper() + "-VIEWS")
    path = name(part)
    (r,) = table("catnip_" + part + "_views")
    check(digest(path) == r["sha"])
    with np.load(path) as f:
        codes = f["codes"]
        check(tuple(f["policies"]) == NAMES)
    check(codes.shape == (int(r["inputs"]), len(NAMES), 4) and checksum(codes) == r["key"])
    return codes


def prepare(part):
    from .catnip_features import reload
    from .catnip_fit import read
    from .lilac_inputs import requests

    s, x = reload(part)
    questions = requests(part)
    beta = read()
    submissions = []
    stats = []
    for i, (q, page) in enumerate(zip(questions, s.pages, strict=True)):
        decisions, n, ind = exact(q, page, x[s.location(i)], beta)
        used, lost, distinct = audit(q, decisions)
        submissions.append(decisions)
        stats.append((n, *ind, distinct))
        if (i + 1) % 1000 == 0:
            print("audited", part, i + 1, flush=True)
    codes = np.stack(submissions)
    stats = np.asarray(stats)
    return codes, dict(
        part=part,
        inputs=len(codes),
        views=codes.size,
        distinct=int(stats[:, 3].sum()),
        paths=int(stats[:, 0].sum()),
        maximum=int(stats[:, 0].max()),
        short=int(stats[:, 1].sum()),
        middle=int(stats[:, 2].sum()),
        rules=len(NAMES),
        nested=int(NESTED.sum()),
        inquiry=signature(questions),
        key=checksum(codes),
    )


def run(part, action):
    check(action in ("export", "verify"))
    check_seals(
        "CATNIP-PLAN",
        "CATNIP-FIT-PLAN",
        "CATNIP-GRADE-PLAN",
        "CATNIP-MODEL",
        "CATNIP-CORE",
        "CATNIP-SOLVE",
        "CATNIP-FITTED",
        "CATNIP-SOLVE-CODE",
        "CATNIP-SCREENS",
        "CATNIP-DISPLAY-CODE",
        "BLUEBELL-VIEWS-CODE",
        "LILAC-INPUTS",
        "AZALEA-SCOPE-CODE",
    )
    if part == "test":
        check_seals("CATNIP-DEV-GRADED")
    codes, row = prepare(part)
    tag = "catnip_" + part + "_views"
    if action == "export":
        save(name(part), dict(codes=codes, policies=np.array(NAMES)))
    row["sha"] = digest(name(part))
    if action == "export":
        write(tag, [row])
    else:
        check(np.array_equal(restore(part), codes))
    check(table(tag) == [{k: str(v) for k, v in row.items()}])
    print("verified", part, action, row["views"], row["distinct"], row["key"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
