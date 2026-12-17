"""Write nested addresses without consulting descriptions and verify all earlier displays."""

import csv
import gzip
import io
import json
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.emphasis import METHODS, PLANS, baseline, choose, protect
from src.portrait import CAPS, Chapter, ensure, rival_table
from src.portrait import METHODS as OLD
from src.story_field import credit
from src.story_signals import LEX
from src.velocity_store import check_seals

from .common import write
from .portrait_write import TARGET as EARLIER
from .portrait_write import make_terms, positions, runs
from .reader_replay import records
from .story_data import HOME, load

TARGET = OUT / "emphasis-positions.npz"
CONTRACT = RESULTS / "emphasis_contract.csv.gz"
MATCHED = tuple(t for t in METHODS if t in OLD)


def store_csv(path, rows):
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def unpack(blob, cost, ranges):
    bits = np.unpackbits(blob, axis=2, bitorder="little")
    n = len(cost)
    ensure(bits.shape[:2] == (len(METHODS), len(CAPS)) and 0 <= bits.shape[-1] - n < 8)
    ensure(not bits[:, :, n:].any())
    bits = bits[:, :, :n].astype(bool)
    ensure((bits[:, :-1] <= bits[:, 1:]).all())
    allowed = np.zeros(n, bool)
    for a, b in ranges:
        allowed[a:b] = True
        ensure((bits[:, :, a:b] @ cost[a:b] <= CAPS).all())
    ensure(not bits[:, :, ~allowed].any())
    return bits


def volume(r, blob, term_model, specialist):
    split, bid = r["split"], r["book"]
    mark = clock()
    ed = load(split, bid)
    ensure(sha256(ed.text.encode()).hexdigest() == r["source"])
    raw = HOME / f"{split}-{bid}-signals.npz"
    with np.load(raw) as f:
        ensure("label" not in f and np.array_equal(f["cost"], ed.costs))
        start = clock()
        fresh = specialist.predict(f)
        neural = clock() - start
    with np.load(HOME / f"{split}-{bid}-forecast.npz") as f:
        ensure(np.array_equal(fresh, f["flow"]))
    rate = credit(fresh, topic=1.0, weight=(0.1, 0.15, 0.75))
    ranges = [(a, b) for a, b, yes in ed.ranges if yes]
    old = positions(blob, ed, ranges)
    story = json.loads((HOME / f"{split}-{bid}-views.json").read_bytes())["arranged_special"]
    ensure(len(story) - 1 == len(ranges) == int(r["chapters"]))
    init = clock()
    d, units = make_terms(ed, ranges)
    pred = term_model(d)
    table = rival_table(d, pred)
    score = clock()
    masks = np.zeros((len(METHODS), len(CAPS), len(ed)), bool)
    lex = np.array([len(LEX.findall(u.lower())) for u in units])
    contract = []
    features = 0.0
    totals = np.zeros(len(METHODS))
    costs = ed.costs
    for j, (a, b) in enumerate(ranges):
        start = clock()
        x = Chapter.from_text(d, table, pred, j, units[a:b], costs[a:b], int(bid) * 1000 + j)
        prior = baseline(x.size, rate[a:b])
        lexical = lex[a:b]
        features += clock() - start
        for k, name in enumerate(METHODS):
            plan = PLANS[name]
            start = clock()
            core = protect(x.size, lexical, prior, plan.fourths)
            selections = list(choose(x, rate[a:b], prior, core, plan))
            totals[k] += clock() - start
            ensure(len(selections) == len(CAPS))
            for s, (mask, blocked, steps) in enumerate(selections):
                masks[k, s, a:b] = mask
                sel = np.flatnonzero(mask) + a
                text, nruns = runs(ed, sel)
                if name == "specialist":
                    ensure(text == story[j + 1][s])
                if name in MATCHED:
                    ensure(np.array_equal(mask, old[OLD.index(name), s, a:b]))
                shared = mask & prior[s]
                ensure((core[s] <= shared).all())
                ensure(4 * (shared @ lexical) >= plan.fourths[s] * (prior[s] @ lexical))
                ensure(mask @ lexical == len(LEX.findall(text.lower())))
                words = int(mask @ x.size)
                ensure(words == len(text.split()) <= CAPS[s])
                contract.append(
                    dict(
                        split=split,
                        book=bid,
                        branch=j + 1,
                        method=name,
                        slot=s,
                        words=words,
                        runs=nruns,
                        tokens=mask @ lexical,
                        prior=prior[s] @ lexical,
                        common=shared @ lexical,
                        required=core[s] @ lexical,
                        prior_words=prior[s] @ x.size,
                        common_words=shared @ x.size,
                        required_words=core[s] @ x.size,
                        blocked=blocked,
                        steps=steps,
                    )
                )
    packed = np.packbits(masks, axis=2, bitorder="little")
    ensure(np.array_equal(unpack(packed, costs, ranges), masks))
    end = clock()
    costs = dict(
        split=split,
        book=bid,
        chapters=len(ranges),
        units=len(ed),
        words=costs.sum(),
        setup=init - mark,
        score=neural,
        dictionary=score - init,
        features=features,
        choices=totals.sum(),
        audit=end - score - features - totals.sum(),
        total=end - mark,
        bytes_per_method=packed[0].nbytes,
        source=r["source"],
        forecasts=sha256(fresh.tobytes() + pred.tobytes()).hexdigest(),
        masks=sha256(packed.tobytes()).hexdigest(),
    )
    times = [
        dict(split=split, book=bid, method=t, seconds=sec)
        for t, sec in zip(METHODS, totals, strict=True)
    ]
    return packed, costs, contract, times


def main():
    from .address_data import Estimate
    from .story_fit import Forecast

    check_seals(
        "EMPHASIS-PLAN", "EMPHASIS-CODE", "EMPHASIS-LOCAL", "PORTRAIT-POSITIONS", "PORTRAIT-WRITER"
    )
    ensure(not TARGET.exists() and not CONTRACT.exists())
    terms = Estimate()
    specialist = Forecast("flow")
    output = {}
    costs, contracts, timings = [], [], []
    with np.load(EARLIER) as old:
        for r in records("portrait_cost"):
            key = r["split"] + "_" + r["book"]
            a, b, c, d = volume(r, old[key], terms, specialist)
            ensure(key not in output)
            output[key] = a
            costs.append(b)
            contracts.extend(c)
            timings.extend(d)
            print(key, b["chapters"], len(c), round(b["total"], 3), flush=True)
        ensure(tuple(old) == tuple(output))
    np.savez_compressed(TARGET, **output)
    with np.load(TARGET) as f:
        ensure(
            tuple(f) == tuple(output) and all(np.array_equal(f[k], v) for k, v in output.items())
        )
    store_csv(CONTRACT, contracts)
    write("emphasis_cost", costs)
    write("emphasis_times", timings)


if __name__ == "__main__":
    main()
