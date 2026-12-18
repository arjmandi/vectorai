"""Recreate both earlier and five additional guards separately from human annotations."""

import sys
import time
from itertools import batched

import numpy as np

from src.data import CACHE
from src.guten import WIDTHS, check
from src.nutmeg import RULES
from src.nutmeg_place import LABELS, NAMES, apply, verify
from src.oregano import ARMS
from src.oregano_answer import RULES as ANSWER
from src.sumac_data import table
from src.tarragon_stats import SIZES
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .nutmeg_blocks import Inventory
from .oregano_decide import restore
from .oregano_views import inputs, verify_inputs
from .oregano_views import reopen as earlier

BLOCK = 128
HOME = CACHE / "nutmeg"


def pre(part):
    check(part in ("val", "eval"))
    verify_inputs(part)
    check_seals(
        "NUTMEG-PLAN",
        "NUTMEG-CORE",
        "NUTMEG-BLOCKS-CODE",
        "NUTMEG-PLACE-PLAN",
        "NUTMEG-PLACE",
        "NUTMEG-VIEWS-CODE",
        "NUTMEG-" + part.upper() + "-BLOCKS",
        "OREGANO-" + part.upper() + "-DISPLAYS",
    )


def path(part, j):
    return HOME / f"{part}-{j:04d}.npz"


def reopen(part):
    pre(part)
    check_seals(f"NUTMEG-{part.upper()}-VIEWS")
    n = 0
    for j, r in enumerate(table(f"nutmeg_{part}_views")):
        f = path(part, j)
        check(n == int(r["offset"]) and j == int(r["block"]) and part == r["part"])
        check(f.stat().st_size == int(r["bytes"]) and digest(f) == r["sha"])
        with np.load(f) as a:
            d = verify(dict(a), int(r["pages"]))
        for i in range(len(d["runs"])):
            yield {k: v[i] for k, v in d.items()}
        n += int(r["pages"])
    check(n == SIZES[part][0])


def report(part, scores, locked, n):
    rows = []
    for j, a in enumerate(ARMS):
        for i, k in enumerate(RULES):
            for h, w in enumerate(WIDTHS):
                rows.append(
                    dict(
                        part=part,
                        n=n,
                        arm=a,
                        guard=k,
                        width=w,
                        pinned=int(locked[j, i]),
                        **dict(zip(LABELS, map(float, scores[j, i, :, h] / n), strict=True)),
                    )
                )
    return rows


def run(part, act):
    check(act in ("export", "verify", "reopen"))
    pre(part)
    root = f"nutmeg_{part}_views"
    if act == "reopen":
        print("reopened", part, sum(1 for _ in reopen(part)), flush=True)
        return
    if act == "verify":
        check_seals(f"NUTMEG-{part.upper()}-VIEWS")
    HOME.mkdir(exist_ok=True)
    before = table(root) if act == "verify" else None
    start = time.perf_counter()
    targets = restore(part)["word"][:, :: len(ANSWER)]
    inv = Inventory()
    n = 0
    scores = np.zeros((len(ARMS), len(RULES), len(LABELS), 3))
    locked = np.zeros(scores.shape[:2], "i")
    previous = time.perf_counter()

    def records():
        for i, ((pair, a, b), old) in enumerate(zip(inputs(part), earlier(part), strict=True)):
            yield apply(pair, (a, b), inv.add(pair[0]), old, targets[i])

    rows = []
    for j, chunk in enumerate(batched(records(), BLOCK)):
        data = verify({k: np.stack([v[k] for v in chunk]) for k in chunk[0]}, len(chunk))
        scores += data["scores"].sum(0)
        locked += data["locked"].sum(0)
        t = time.perf_counter()
        f = path(part, j)
        check(act == "export" or f.exists())
        sha = save(f, data)
        end = time.perf_counter()
        r = dict(
            part=part,
            block=j,
            offset=n,
            pages=len(chunk),
            methods=len(NAMES),
            records=inv.pages.hexdigest(),
            blocks=inv.blocks.hexdigest(),
            sha=sha,
            bytes=f.stat().st_size,
        )
        if before is None:
            r.update(placement=t - previous, storage=end - t, elapsed=end - start)
        else:
            check(all(str(v) == before[j][k] for k, v in r.items()))
        rows.append(r)
        n += len(chunk)
        previous = end
        print(part, act, n, round(end - start, 2), flush=True)
    inv.verify(part)
    summary = report(part, scores, locked, n)
    if before is None:
        write(root, rows)
        write(root + "_forecast", summary)
    else:
        check(len(rows) == len(before))
    check(table(root + "_forecast") == [{k: str(v) for k, v in r.items()} for r in summary])
    print("verified", part, n, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
