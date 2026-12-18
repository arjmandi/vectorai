"""Lock every exact within-count winner from both original readers."""

import hashlib
import sys

import numpy as np

from src.data import CACHE
from src.guten import check
from src.jute import POLICIES, K, Sweep
from src.jute_candidates import candidates
from src.oregano import ARMS
from src.oregano_answer import RULES
from src.oregano_records import observed
from src.sumac_data import table
from src.tarragon_stats import SIZES
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lupine_read import stamp
from .oregano_decide import restore


def path(part):
    check(part in ("val", "eval"))
    return CACHE / f"jute-{part}-counts.npz"


def reopen(part):
    check_seals("JUTE-" + part.upper() + "-COUNTS")
    (r, *_) = table("jute_" + part + "_counts")
    p = path(part)
    check(int(r["bytes"]) == p.stat().st_size and r["sha"] == digest(p))
    with np.load(p) as z:
        return dict(z)


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify"))
    check_seals(
        "JUTE-PLAN",
        "JUTE-CORE",
        "JUTE-COLLECT-CODE",
        "OREGANO-ANSWER-PLAN",
        "OREGANO-DECIDE-CODE",
        "OREGANO-FIELD",
    )
    base = restore(part)
    src = hashlib.sha256()
    out = []
    for i, records in enumerate(observed(part)):
        stamp(src, records[0])
        out.append(candidates(records, base, i))
        if i % 1000 == 0:
            print(part, i, flush=True)
    check(src.hexdigest() == str(base["records"]) and len(out) == SIZES[part][0])
    x = {k: np.stack([v[k] for v in out]) for k in out[0]}
    x.update(records=base["records"])
    p = path(part)
    if act == "export":
        sha = save(p, x)
    else:
        z = reopen(part)
        check(set(z) == set(x) and all(np.array_equal(z[k], x[k]) for k in x))
        sha = digest(p)
    rows = []
    for j, key in enumerate(ARMS):
        for kind in POLICIES:
            effect = Sweep.make(x["scores"][:, j], x["key"][:, j], kind)
            a = effect.choice(0)
            check(np.array_equal(a + 1, base["sizes"][:, j * len(RULES)]))
            active = effect.ok
            check(active.shape == (len(out), K))
            rows.append(
                dict(
                    part=part,
                    arm=key,
                    reward=kind,
                    n=len(a),
                    issued=int((a >= 0).sum()),
                    multiple=int((a > 0).sum()),
                    available=int(active.sum()),
                    ties=int((active & (effect.lo == effect.hi)).sum()),
                    grid=len(effect.candidates()),
                    sha=sha,
                    bytes=p.stat().st_size,
                )
            )
    name = "jute_" + part + "_counts"
    if act == "export":
        write(name, rows)
    check(table(name) == [{k: str(v) for k, v in r.items()} for r in rows])
    print("verified", part, len(out), sha, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
