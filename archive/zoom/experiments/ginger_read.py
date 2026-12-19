"""Record transferred input hashes, word coordinates, and neural calls. No annotations."""

import sys
from time import perf_counter as clock

import numpy as np

from src.caraway_rank import LIMIT, NAMES
from src.caraway_reader import WordReader, collect, network
from src.cumin_read import verify_samples
from src.cumin_train import restore
from src.ginger import N, Source, load_np, public, rows
from src.ginger_read import MODES, OBS, candidates, geometry, path, pieces, positions
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .caraway_read import candidates as read_samples
from .common import write


def locate():
    d = positions(candidates(Source.make(r, True) for r in rows()))
    h = save(OBS, d)
    n = len(d["selected"])
    check(n == N)
    return [
        dict(
            n=n,
            candidates=len(d["point"]),
            words=len(d["bits"]),
            rankers=len(NAMES),
            slots=int((d["selected"] >= 0).sum()),
            limit=LIMIT,
            bytes=OBS.stat().st_size,
            sha=h,
        )
    ]


def read(mode, action):
    import torch

    z = WordReader()
    torch.use_deterministic_algorithms(True)
    net = network()
    if mode == "trained":
        net = restore(net)
    d = geometry()
    results = []
    old = None if action == "export" else public(mode + "_reads")
    previous = public("original_reads") if mode == "trained" else None
    t = clock()
    for i, offset, buf in pieces():
        samples = []
        for j, s in enumerate(buf, offset):
            samples.extend(read_samples(z, j, s.ids, d, d, offset, (j - offset) < 2))
        f = path(mode, i)
        if not f.exists() or (action == "verify" and i == 0):
            x, _ = collect(net, samples, len(buf) * LIMIT)
            h = save(f, x)
        else:
            if old is not None:
                h = old[i]["sha"]
            else:
                from src.tulip import digest

                h = digest(f)
            x = load_np(f, h)
        key = verify_samples(x, samples)
        check(
            np.isfinite(x["score"]).all()
            and np.isfinite(x["null"]).all()
            and len(x["sizes"]) == x["ptr"][-1] == len(x["score"])
            and (x["score"][x["sizes"] == 0] == -10000.0).all()
        )
        rec = dict(
            block=i,
            start=offset,
            pages=len(buf),
            slots=int((d["selected"][offset : offset + len(buf)] >= 0).sum()),
            reads=len(samples),
            words=len(x["score"]),
            used=int(x["data"][:, 2].sum()),
            padded=int(x["data"][:, 5].sum()),
            qtrunc=sum(v.query > 60 for v in samples),
            inputs=key,
            bytes=f.stat().st_size,
            sha=h,
        )
        if previous is not None:
            check(
                all(str(v) == previous[i][k] for k, v in rec.items() if k not in ("sha", "bytes"))
            )
        results.append(rec)
        print(mode, i, rec["reads"], rec["used"], round(clock() - t, 3), flush=True)
    check(sum(v["pages"] for v in results) == N)
    return results


def run(stage, action):
    check(stage in ("locations", *MODES) and action in ("export", "verify"))
    check_seals(
        "GINGER-PLAN",
        "GINGER-SOURCE-PLAN",
        "GINGER-INPUTS",
        "GINGER-INPUT-CODE",
        "GINGER-READ-PLAN",
        "GINGER-READ-CODE",
        "CARAWAY-READ-CODE",
        "CARAWAY-OBSERVATION-CODE",
        "CARAWAY-FITTED",
        "CARAWAY-RANK-CODE",
        "CUMIN-READ-CODE",
        "CARAWAY-SCOPE-CODE",
    )
    key = "locations" if stage == "locations" else stage + "_reads"
    if action == "verify":
        check_seals("GINGER-" + key.replace("_", "-").upper())
    if stage != "locations":
        check_seals("GINGER-LOCATIONS")
    if stage == "trained":
        check_seals("GINGER-ORIGINAL-READS", "CUMIN-TRAINED")
    data = locate() if stage == "locations" else read(stage, action)
    if action == "export":
        write("ginger_" + key, data)
    check(public(key) == [{k: str(v) for k, v in row.items()} for row in data])
    if stage == "locations":
        geometry()
    print("verified", stage, action, len(data), sum(r.get("reads", 0) for r in data))


if __name__ == "__main__":
    run(*sys.argv[1:])
