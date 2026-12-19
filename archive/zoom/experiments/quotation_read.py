"""Select the order of whole source quotations without using their reference."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.data import RESULTS
from src.edit_features import OBSERVED
from src.overview import STOP
from src.quotation_flow import Layout, combine, totals
from src.quotation_game import FIELDS, SHOW, Market
from src.subview_offer import WIDTH

from .common import write
from .edit_build import features, get
from .ladder_views import LEVELS
from .route_controls import SETTINGS, SPECS, dictionary
from .route_grade import verified
from .route_read import LIMIT, RULES, cache
from .scidata import load


def output(group):
    return RESULTS / f"quotation_plans_{group}.npz"


def check(keys):
    for name in keys:
        for line in Path("SUBVIEW_QUOTES" + name + ".sha256").read_text().splitlines():
            sha, path = line.split(None, 1)
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
                raise ArithmeticError("Unexpected change to " + path)


def controls(doc, obs, info, j, view, q, choice):
    r = len(q.sizes)
    spec = SPECS["word"][choice["word"]]
    where = np.searchsorted(doc.group.positions, view)
    heads = OBSERVED if spec["head"] == "mean" else (spec["head"],)
    z = np.mean([obs.predictions[h][where, j].astype(float) for h in heads], 0)
    local = (1 - spec["mix"]) * z[:, 0] + spec["mix"] * z[:, 1]
    local += np.r_[np.diff(view) == 1, False] * spec["adjacent"] * z[:, 2]
    credit = totals(np.bincount(q.owners, weights=local, minlength=r))
    spec = SPECS["lexical"][choice["lexical"]]
    frequency, title = info
    masks = {}
    for owner, i in zip(q.owners, view, strict=True):
        for t in doc.terms[i]:
            masks[t] = masks.get(t, 0) | (1 << int(owner))
    w = [
        (0.35 if t in STOP else 1.0)
        * (spec["title"] if t in title else 1.0)
        * np.log(2 + frequency[t]) ** spec["exponent"]
        for t in masks
    ]
    rho = spec["rho"]
    if rho == 0:
        lexical = combine(list(masks.values()), w, r)
    else:
        lexical = np.zeros(1 << r)
        index = {t: np.zeros(r, dtype=int) for t in masks}
        for owner, i in zip(q.owners, view, strict=True):
            for t in doc.terms[i]:
                index[t][owner] += 1
        for weight, c in zip(w, index.values(), strict=True):
            amount = totals(c)
            lexical += weight * (amount if rho == 1 else (1 - rho**amount) / (1 - rho))
    return credit, lexical


def cases(group, rows, ids, counts):
    choices = json.loads(SETTINGS.read_text())
    if RULES[: len(FIELDS)] != FIELDS:
        raise ValueError("Column mismatch")
    n = 0
    for p, schedule in rows.items():
        with np.load(cache(p)) as f:
            for (doc, obs), record, (_, i, ident, earlier) in zip(
                features(p), load(p), schedule, strict=True
            ):
                if not (
                    ident == doc.identifier == ids[n] == record["id"]
                    and i == doc.i
                    and doc.target is None
                    and "targets" not in record
                ):
                    raise ArithmeticError("Inconsistent inputs")
                info = dictionary(record)
                views = get(p, i, True).unpack(earlier["direct"])
                for j, (view, k) in enumerate(zip(views, counts[n], strict=True)):
                    if k < 2:
                        continue
                    grid = f[f"{i}_{j}"][: len(FIELDS)]
                    t = time.perf_counter()
                    q = Layout.build(view, doc.z[list(view)], WIDTH)
                    if len(q.share) != k or doc.group.scope.omitted(view):
                        raise ArithmeticError("Changed whitespace groups or source protection")
                    local = controls(doc, obs, info, j, view, q, choices[LEVELS[j]])
                    u = time.perf_counter()
                    market = Market.from_field(q, grid, local)
                    cost = dict(build=u - t, field=time.perf_counter() - u)
                    limits = WIDTH * np.arange(1, k + 1)
                    yield doc, n, j, view, q, limits, market, cost
                n += 1
    if n != len(ids):
        raise ArithmeticError("Unexpected cohort")


def signature(market):
    digest = hashlib.sha256()
    for table in (market.inside, market.sets):
        digest.update(np.ascontiguousarray(table).data)
    return digest.hexdigest()


def run(group, smoke=False):
    if not smoke:
        check(["", "_PLAN"])
    rows, ids, _, counts = verified(group)
    start = time.perf_counter()
    plans = np.full((len(ids), 3, len(SHOW), LIMIT), -1, dtype=np.int32)
    hashes = np.full((len(ids), 3), "", dtype="U64")
    stats = []
    for doc, n, j, view, q, cap, market, cost in cases(group, rows, ids, counts):
        t = time.perf_counter()
        plan, sv, all_value = market.serve(q.sizes, cap)
        paid = time.perf_counter() - t
        plans[n, j, :, : len(cap)] = plan
        hashes[n, j] = signature(market)
        stats.append(
            dict(
                id=doc.identifier,
                part=doc.part,
                index=doc.i,
                level=LEVELS[j],
                blocks=len(cap),
                runs=len(q.sizes),
                words=len(view),
                masks=1 << len(q.sizes),
                **cost,
                solve=paid,
                interval=sv[0],
                any=all_value[0],
            )
        )
        if n % 120 == 0 and j == 2:
            print(group, doc.part, n, len(stats), round(time.perf_counter() - start, 2), flush=True)
        if smoke and n == 10:
            print(stats[-1])
            return
    record = dict(ids=ids, counts=counts, plan=plans, sha256=hashes, method=SHOW)
    if output(group).exists():
        with np.load(output(group)) as f:
            if any(not np.array_equal(f[k], v) for k, v in record.items()):
                raise ArithmeticError("Changed quotation schedule")
    else:
        np.savez_compressed(output(group), **record)
    write("quotation_timing_" + group, stats)
    print("sealed", group, len(ids), len(stats), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], "smoke" in sys.argv)
