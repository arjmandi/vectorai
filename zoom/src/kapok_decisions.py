"""Keep only private numerical scores and bank indices. Public checksums bind the inputs."""

import numpy as np

from .guten import check
from .kapok import SIZES
from .kapok_bank import HOME
from .kapok_decide import verify
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals


def path(part, j):
    check(part in ("val", "eval") and j >= 0)
    return HOME / f"choices-{part}-{j:04d}.npz"


def records(part):
    check_seals(
        "KAPOK-DECIDE-PLAN",
        "KAPOK-DECIDE",
        "KAPOK-APPLY-CODE",
        "KAPOK-MODELS",
        "KAPOK-" + part.upper() + "-DECISIONS",
        "KAPOK-" + part.upper() + "-BANK",
    )
    n = 0
    for j, (r, b) in enumerate(
        zip(table("kapok_" + part + "_decisions"), table("kapok_" + part + "_bank"), strict=True)
    ):
        check(all(r[k] == b[k] for k in ("block", "offset", "pages", "distinct", "inputs")))
        f = path(part, j)
        check(digest(f) == r["sha"] and f.stat().st_size == int(r["bytes"]))
        with np.load(f) as z:
            d = verify(dict(z))
        check(
            int(r["offset"]) == n and int(r["block"]) == j and len(d["choice"]) == int(r["pages"])
        )
        check(len(d["logits"]) == int(r["distinct"]))
        n += len(d["choice"])
        yield r, d
    check(n == SIZES[part])


def stream(part):
    for _, d in records(part):
        for i, (a, z) in enumerate(zip(d["ptr"][:-1], d["ptr"][1:], strict=True)):
            yield (
                d["choice"][i],
                d["scores"][i],
                d["logits"][a:z],
                d["outer"][a:z],
                d["support"][a:z],
            )
