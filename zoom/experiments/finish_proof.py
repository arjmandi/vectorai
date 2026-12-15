"""Numerical audit, keeping the already selected windows intact as the deployment arm."""

import json
import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd
import zstandard as zstd

from src.data import CACHE, OUT
from src.finish_proof import dumps, record
from src.finish_tree import search, verify

from .common import write
from .finish_pages import Edition
from .finish_read import TEST
from .finish_select import STEPS, TOL, WINNERS, development, objective, targets
from .hop_data import titles
from .turn_inputs import answers
from .volume_data import gold

BITS = 40
LEAVES = 128


def filename(stage):
    return (OUT if stage == "test" else CACHE / "finish") / f"finish-{stage}-proofs.jsonl.zst"


def compare(one, i, levels, p, config):
    f = objective(one, i, one.positions(i, p.keys), config)
    old = None
    for limit in (256, 512):
        c = p.menu(config["kind"], config["whole"], old, budget=limit)
        r = c.optimize(f, limit, STEPS, TOL)
        flags = r.reading()
        used = p.verify(flags, limit, old)
        before = clock()
        visits = 0
        for bound in (LEAVES, 512, 2048, 8192):
            bits = BITS
            proof, ans = search(f, c.menus, limit, bound, bits, r.selected[-1])
            visits += ans.leaves
            if not ans.exact and ans.gap * 1000000 <= ans.full:
                for bits in (80, 128):
                    ans = verify(f, c.menus, limit, proof, bits)
                    if ans.exact:
                        break
            if ans.exact or ans.leaves < bound:
                break
        stopped = clock()
        leaf = record(one.j * 100000 + i, f, c.menus, limit, proof, ans, bits)
        exact = [m.flags(t) for m, t in zip(c.menus, ans.plan, strict=True)]
        alternate = p.verify(exact, limit, old)
        value = f.value([v.cover[t] for v, t in zip(c.menus, ans.plan, strict=True)])
        if value < r.stats[-1, 1] - 1e-8:
            raise ArithmeticError("Lost incumbent")
        yield (
            leaf,
            dict(
                cap=limit,
                words=used,
                improved_words=alternate,
                count=ans.leaves,
                visited=visits,
                precision=bits,
                exact=int(ans.exact),
                clear=int(ans.gap * 200 <= ans.full),
                solved=int(ans.gap * 1000000 <= ans.full),
                residual=ans.gap / max(ans.full, 1),
                old_score=r.stats[-1, 1],
                refined_score=value,
                full_score=r.stats[-1, 3],
                change=value - r.stats[-1, 1],
                updated=int(not np.array_equal(ans.plan, r.selected[-1])),
                better=int(value - r.stats[-1, 1] > 1e-9),
                seconds=stopped - before,
            ),
        )
        old = flags


def run(stage):
    if stage not in ("val", "pilot", "test"):
        raise ValueError("Choose val, pilot, or test")
    config = json.loads(WINNERS.read_bytes())["field"]
    refs = answers() if stage == "val" else None
    data = []
    path = filename(stage)
    work = path.with_suffix(".partial")
    with work.open("wb") as fd, zstd.ZstdCompressor(level=7).stream_writer(fd) as archive:
        for j in titles("val") if stage == "val" else [16] if stage == "pilot" else TEST:
            start = clock()
            b = Edition(j, device=stage == "test")
            y = gold(j) if stage == "val" else None
            for i, levels in development(b) if stage == "val" else b.requests:
                if stage == "val":
                    q, a, sites = targets(b.x, y, i, refs)
                    if not (a and a.strip() and all(sites)):
                        continue
                p = b.prepare(i, levels)
                for leaf, detail in compare(b, i, levels, p, config):
                    archive.write(dumps(leaf))
                    data.append(dict(book=j, item=leaf["item"], **detail))
            print(
                j,
                len(data),
                round(clock() - start, 3),
                sum(d["exact"] for d in data),
                max(d["count"] for d in data),
                flush=True,
            )
    x = pd.DataFrame(data)
    assert len(x) == {"val": 1366, "pilot": 16, "test": 2732}[stage]
    work.replace(path)
    tag = "finish_proof_" + stage
    write(tag + "_items", data)
    records = []
    for cap, g in x.groupby("cap"):
        row = dict(
            cap=cap,
            n=len(g),
            exact=g.exact.sum(),
            within=g.clear.sum(),
            solved=g.solved.sum(),
            updated=g.updated.sum(),
            better=g.better.sum(),
            change=g.change.mean(),
            max_gain=g.change.max(),
            peak=g.residual.max(),
            leaves=g["count"].mean(),
            maximum=g["count"].max(),
            seconds=g.seconds.sum(),
            max_time=g.seconds.max(),
            bytes=path.stat().st_size,
        )
        records.append(row)
    write(tag, records)
    print(pd.DataFrame(records).round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
