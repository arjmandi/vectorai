"""Write the selected source addresses before opening any account from this panel."""

import json
import sys
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.data import OUT
from src.distinction import PREVIOUS, prepare, test_set, validation
from src.distinction import write as select
from src.emphasis import METHODS
from src.portrait import CAPS, ensure
from src.velocity_store import check_seals

from .common import write
from .emphasis_write import TARGET, unpack
from .portrait_write import runs
from .reader_replay import records
from .story_data import load

PLAN = OUT / "distinction-choice.json"


def configuration(which):
    ensure(which in ("val", "test"))
    if which == "val":
        return validation()
    check_seals("DISTINCTION-CHOICE")
    d = json.loads(PLAN.read_bytes())
    return test_set(d["main"], d["control"])


def address(which):
    ensure(which in ("val", "test"))
    return OUT / f"distinction-{which}.npz"


def prior(split, ed, r, arr):
    ensure(
        sha256(ed.text.encode()).hexdigest() == r["source"]
        and sha256(arr.tobytes()).hexdigest() == r["masks"]
        and split == r["split"]
    )
    ranges = [(a, b) for a, b, yes in ed.ranges if yes]
    original = unpack(arr, ed.costs, ranges)
    return {k: original[METHODS.index(k)] for k in PREVIOUS}


def open_masks(arr, ed, choices, old):
    pairs = [(a, b) for a, b, yes in ed.ranges if yes]
    n = len(ed)
    raw = np.unpackbits(arr, axis=2, bitorder="little")
    ensure(
        raw.shape[:2] == (len(choices), len(CAPS))
        and 0 <= raw.shape[2] - n < 8
        and not raw[:, :, n:].any()
    )
    real = np.zeros(n, bool)
    for a, b in pairs:
        real[a:b] = True
        ensure(np.all(raw[:, :, a:b] @ ed.costs[a:b] <= CAPS))
    ensure(not raw[:, :, :n][:, :, ~real].any())
    value = raw[:, :, :n].astype(bool)
    for mask, kind in zip(value, choices.values(), strict=True):
        ensure(kind.restart or (mask[:-1] <= mask[1:]).all())
    return {**old, **dict(zip(choices, value, strict=True))}


def compile_book(split, r, ed, old, choices, estimates, ensemble, models):
    from .distinction_fit import inputs

    t0 = clock()
    bid = r["book"]
    src = inputs(split, bid, ed, ensemble, estimates)
    t1 = clock()
    forecasts = models(src.x)
    ensure(all(len(q) == len(src.x) and np.isfinite(q).all() for q in forecasts.values()))
    t2 = clock()
    items = prepare(src, forecasts)
    t3 = clock()
    result = np.zeros((len(choices), len(CAPS), len(ed)), np.uint8)
    steps = []
    cost = []
    for k, (name, rule) in enumerate(choices.items()):
        start = clock()
        masks, log = select(items, rule)
        spent = clock() - start
        result[k][:, src.order] = masks
        for tier, row in enumerate(log):
            steps.append(dict(split=split, book=bid, method=name, slot=tier, **row))
        cost.append(dict(split=split, book=bid, method=name, seconds=spent))
    t4 = clock()
    packed = np.packbits(result, axis=2, bitorder="little")
    all_masks = open_masks(packed, ed, choices, old)
    contract = []
    for name, m in all_masks.items():
        for j, (a, b) in enumerate(src.ranges):
            known = set()
            addr = src.order[a:b]
            for tier, cap in enumerate(CAPS):
                chosen = m[tier, addr]
                ids = addr[chosen]
                text, pieces = runs(ed, ids)
                count = len(text.split())
                drop = int(ed.costs[sorted(known - set(ids))].sum())
                common = int(ed.costs[ids[old["specialist"][tier, ids]]].sum())
                ensure(
                    count == int(ed.costs[ids].sum()) <= cap and (not drop or choices[name].restart)
                )
                contract.append(
                    dict(
                        split=split,
                        book=bid,
                        method=name,
                        chapter=j + 1,
                        slot=tier,
                        words=count,
                        common=common,
                        lexical=int(src.lexical[a:b][chosen].sum()),
                        runs=pieces,
                        dropped=drop,
                    )
                )
                known = set(ids)
    stats = dict(
        split=split,
        book=bid,
        chapters=len(items),
        units=len(ed),
        words=int(ed.costs.sum()),
        source=r["source"],
        policies=len(choices),
        bytes_each=packed.nbytes // len(choices),
        sha=sha256(packed.tobytes()).hexdigest(),
        inputs=t1 - t0,
        predict=t2 - t1,
        projection=t3 - t2,
        write=t4 - t3,
        check=clock() - t4,
    )
    return packed, stats, cost, steps, contract


def main(split, pilot=False):
    from src.data import RESULTS

    from .address_data import Estimate
    from .distinction_fit import Models
    from .emphasis_write import store_csv
    from .story_fit import Forecast

    check_seals(
        "DISTINCTION-PLAN",
        "DISTINCTION-MENU",
        "DISTINCTION-SIGNALS",
        "DISTINCTION-WRITER",
        "EMPHASIS-CODE",
        "EMPHASIS-LOCAL",
        "EMPHASIS-MASKS",
        "PORTRAIT-WRITER",
    )
    choices = configuration(split)
    ensure(not pilot or split == "val")
    path = address(split)
    ensure(pilot or not path.exists())
    estimates, ensemble, models = Estimate(), Forecast("flow"), Models()
    output = {}
    volumes = []
    costs = []
    levels = []
    contract = []
    t = clock()
    with np.load(TARGET) as f:
        for r in records("emphasis_cost"):
            if r["split"] != split:
                continue
            bid = r["book"]
            ed = load(split, bid)
            old = prior(split, ed, r, f[split + "_" + bid])
            blob, info, c, s, rows = compile_book(
                split, r, ed, old, choices, estimates, ensemble, models
            )
            ensure(bid not in output and info["chapters"] == int(r["chapters"]))
            output[bid] = blob
            volumes.append(info)
            costs.extend(c)
            levels.extend(s)
            contract.extend(rows)
            print(
                split,
                bid,
                len(output),
                len(rows),
                round(clock() - t, 3),
                max(v["error"] for v in s),
                flush=True,
            )
            if pilot and len(output) == 2:
                return
    ensure(len(output) == (19 if split == "val" else 15))
    np.savez_compressed(path, **output)
    prefix = "distinction_" + split + "_"
    write(prefix + "cost", volumes)
    write(prefix + "times", costs)
    write(prefix + "potential", levels)
    store_csv(RESULTS / (prefix + "contract.csv.gz"), contract)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"], ["pilot"]))
    main("val" if sys.argv[1] == "pilot" else sys.argv[1], sys.argv[1] == "pilot")
