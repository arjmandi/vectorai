"""Recompute the grouped model on the exact subset lattice. No edit or answer inputs."""

import sys
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.lantana import fingerprint, pieces, receipt, samples
from src.myrtle import SEED
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lantana_inputs import HOME, PARTS, compare, started
from .lobelia_read import read

ARM = "grouped"
REPEAT = SEED + 207


def metadata(part):
    check_seals(
        "LANTANA-PLAN",
        "LANTANA-READ-PLAN",
        "LANTANA-CORE",
        "LANTANA-INPUTS",
        "LANTANA-INPUT-CODE",
        "LANTANA-READ-CODE",
        "LOBELIA-GROUPED-READ",
        "LOBELIA-GROUPED-FIT",
    )
    check(part in PARTS)
    f = HOME / (part + "_inputs.npz")
    items = [x for x in table("lantana_inputs") if x["part"] == part]
    check(len(items) == 4 and {v["sha"] for v in items} == {digest(f)})
    with np.load(f) as z:
        return z["masks"], z["ptr"], z["length"]


def target(part, j):
    return HOME / (part + f"_subset_{j:03}.npz")


def key(part):
    return "lantana_" + part + "_read"


def records(part):
    check(part in PARTS)
    check_seals("LANTANA-" + part.upper() + "-READ")
    return table(key(part))


def observed(part):
    masks, ptr, length = metadata(part)
    arr = np.full((ptr[-1], 3), np.nan, "f")
    for j, ((a, b), r) in enumerate(zip(pieces(ptr), records(part), strict=True)):
        f = target(part, j)
        check(digest(f) == r["sha"] and int(r["first"]) == a and int(r["stop"]) == b)
        with np.load(f) as z:
            score = z["scores"]
        check(score.shape == (ptr[b] - ptr[a], 3) and np.isfinite(score).all())
        check(fingerprint(score) == r["logits"])
        arr[ptr[a] : ptr[b]] = score
    check(np.isfinite(arr).all() and np.array_equal(arr[ptr[:-1, None] + masks], read(ARM, part)))
    return masks, ptr, length, arr


def run(part, act):
    import mlx.core as mx

    from src.lobelia_net import infer, start

    from .lobelia_train import reopen, seal

    check(act in ("export", "verify"))
    init = clock()
    masks, ptr, length = metadata(part)
    verify = act == "verify"
    prior = records(part) if verify else []
    t, rows, info, base = started(part)
    check(np.array_equal(masks, info[1]) and np.array_equal(ptr, info[2]))
    previous = read(ARM, part)
    plan = [x for x in table("lantana_blocks") if x["part"] == part]
    seal()
    mx.set_cache_limit(160 * 1024**2)
    model, _, _ = start()
    r = reopen(ARM, model)
    ready = clock()
    out = []
    for j, ((a, b), details) in enumerate(zip(pieces(ptr), plan, strict=True)):
        begin = clock()
        p, ix = samples(t, rows, info, base, a, b)
        check(np.array_equal(p.length, length[ptr[a] : ptr[b]]))
        d = dict(part=part, **receipt(p, ix, a, b))
        compare(d, details)
        built = clock()
        score, fee = infer(model, p, REPEAT if verify else None)
        stop = clock()
        check(score.shape == (ptr[b] - ptr[a], 3) and np.isfinite(score).all())
        check(np.array_equal(score[ix], previous[a:b]) and fee == d["padded"])
        f = target(part, j)
        check(f.exists() or not verify)
        sha = save(f, dict(scores=score))
        v = dict(
            **d,
            block=j,
            weights=r["sha"],
            arm=ARM,
            epoch=r["epoch"],
            checked=ix.size,
            logits=fingerprint(score),
            sha=sha,
        )
        if verify:
            compare(v, {k: prior[j][k] for k in v})
        stats = dict(
            **v,
            init=(ready - init if not j else 0.0),
            encoding=built - begin,
            inference=stop - built,
            checking=clock() - stop,
            peak=mx.get_peak_memory(),
        )
        out.append(stats)
        print(
            part,
            act,
            j,
            a,
            b,
            int(ptr[b]),
            round(stop - built, 3),
            round(clock() - ready, 2),
            sha[:12],
            flush=True,
        )
    if verify:
        check(len(prior) == len(out))
        observed(part)
    else:
        write(key(part), out)
    print(part, act, len(out), sum(x["checked"] for x in out), round(clock() - init, 3), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
