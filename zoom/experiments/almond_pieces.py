"""Recreate all half-precision reader input streams from the original unmarked pages."""

import sys
from itertools import islice
from time import perf_counter as clock

from src.almond_read import blocks, key, pack, path, reopen, replay
from src.caraway import TEST, TRAIN
from src.caraway_features import pages
from src.caraway_rank import located, observation
from src.caraway_reader import BOUNDARY, WordReader
from src.cumin_read import verify_samples
from src.guten import check
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .caraway_read import bundles, candidates, replay_capture
from .common import write


def seal():
    check_seals(
        "ALMOND-READ-PLAN",
        "ALMOND-READ-CORE",
        "ALMOND-PIECES-CODE",
        "CARAWAY-READ-CODE",
        "CARAWAY-RANKINGS",
        "CARAWAY-OBSERVATIONS",
        "CUMIN-READ-CODE",
        *["CUMIN-READ-" + s.upper() for s in (TRAIN, TEST)],
        *["CARAWAY-READ-" + s.upper() for s in (TRAIN, TEST)],
    )


def run(action):
    check(action in ("export", "verify"))
    seal()
    z = WordReader()
    start = clock()
    for which in (TRAIN, TEST):
        refs = list(blocks(which))
        out = []
        for r, w, m in bundles():
            check(r["shard"] == w["shard"] == m["shard"])
            if r["split"] != which:
                continue
            d = observation(w)
            ranks = located(m)
            q = pages(r)
            for block, offset in enumerate(range(0, int(r["n"]), BOUNDARY)):
                row, prior = refs[len(out)]
                check((r["shard"], block) == key(row) and int(row["offset"]) == offset)
                old = replay_capture(row)
                buf = list(islice(q, BOUNDARY))
                samples = []
                for j, (s, k, _) in enumerate(buf):
                    if k != "excluded":
                        samples.extend(
                            candidates(z, offset + j, s, d, ranks, offset, block == 0 and j < 2)
                        )
                check(
                    len(samples) == int(row["reads"])
                    and verify_samples(old, samples) == prior["inputs"]
                )
                corpus = pack(old, samples)
                f = path(row, "pieces")
                if action == "verify":
                    check(f.exists())
                h = save(f, corpus)
                current = dict(prior, bytes=f.stat().st_size, sha=h)
                loaded = replay(old, reopen(current, "pieces"), current["inputs"])
                check(len(loaded) == len(samples))
                out.append(current)
                if block % 10 == 0:
                    print(which, len(out), len(refs), round(clock() - start, 2), flush=True)
            check(next(q, None) is None)
        check(len(out) == len(refs))
        name = "almond_pieces_" + which
        if action == "export":
            write(name, out)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in out])
        print(
            "verified",
            which,
            len(out),
            sum(int(r["reads"]) for r in out),
            sum(r["bytes"] for r in out),
            flush=True,
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
