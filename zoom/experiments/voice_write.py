"""Sealed text positions and predicted directions, produced from the source alone."""

import json
import sys
from contextlib import contextmanager
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.distinction import prepare as vocabulary
from src.portrait import CAPS, ensure
from src.velocity_store import check_seals
from src.voice_encoder import digest
from src.voice_menu import PAST, evaluation, validation
from src.voice_views import directions, prepare
from src.voice_views import write as present

from . import distinction_write as prior
from .common import write
from .emphasis_write import store_csv
from .portrait_write import runs
from .reader_replay import records
from .story_data import load
from .voice_encode import HOME, location

CHOICE = OUT / "voice-choice.json"


def old_names(split):
    ensure(split in ("val", "test"))
    return tuple(n for n in PAST if split == "test" or n != "effect_own_50")


def menu(split):
    ensure(split in ("val", "test"))
    if split == "val":
        return validation()
    check_seals("VOICE-CHOICE")
    settings = json.loads(CHOICE.read_bytes())
    return evaluation(settings["main"], settings["control"])


def output(split):
    ensure(split in ("val", "test"))
    return OUT / f"voice-{split}.npz"


@contextmanager
def archive(split):
    check_seals(
        "DISTINCTION-" + split.upper() + "-POSITIONS", "DISTINCTION-WRITER", "EMPHASIS-MASKS"
    )
    first = {r["book"]: r for r in records("emphasis_cost") if r["split"] == split}
    second = {r["book"]: r for r in records("distinction_" + split + "_cost")}
    opts = prior.configuration(split)
    with np.load(prior.TARGET) as f, np.load(prior.address(split)) as g:
        ensure(set(first) == set(second) == set(g.files))

        def restore(bid, ed):
            baseline = prior.prior(split, ed, first[bid], f[split + "_" + bid])
            arr = g[bid]
            ensure(sha256(arr.tobytes()).hexdigest() == second[bid]["sha"])
            current = prior.open_masks(arr, ed, opts, baseline)
            return {k: current[k] for k in old_names(split)}

        yield first, restore


def contracts(split, bid, edition, views, settings, src):
    rows = []
    for name, masks in views.items():
        for j, (a, b) in enumerate(src.ranges):
            addr = src.order[a:b]
            earlier = set()
            for s, cap in enumerate(CAPS):
                chosen = masks[s, addr]
                ids = addr[chosen]
                text, pieces = runs(edition, ids)
                count = len(text.split())
                dropped = int(edition.costs[sorted(earlier - set(ids))].sum())
                common = int(edition.costs[ids[views["specialist"][s, ids]]].sum())
                ensure(
                    count == int(edition.costs[ids].sum()) <= cap
                    and (not dropped or settings[name].restart)
                )
                rows.append(
                    dict(
                        split=split,
                        book=bid,
                        method=name,
                        chapter=j + 1,
                        slot=s,
                        words=count,
                        common=common,
                        lexical=int(src.lexical[a:b][chosen].sum()),
                        runs=pieces,
                        dropped=dropped,
                    )
                )
                earlier = set(ids)
    return rows


def estimate(split, bid, ed, meta, resources, trained):
    import torch

    from .voice_fit import extract, standard

    net, mu, sd = trained
    src, p, u, forecasts, x = extract(split, bid, ed, meta, resources)
    with torch.inference_mode():
        lgt = net(torch.from_numpy(standard(x, mu, sd))).numpy().astype("d")
    q = directions(u, p, src.cost, lgt)
    return src, p, u, lgt, q, forecasts


def predict(split, bid, ed, meta, resources, trained, opts, old, pilot=False):
    a = clock()
    src, p, u, lgt, q, forecasts = estimate(split, bid, ed, meta, resources, trained)
    b = clock()
    archive_file = HOME / f"{split}-{bid}-forecast.npz"
    if not pilot:
        np.savez(archive_file, ptr=p, cost=src.cost, idx=src.order, logits=lgt, **q)
    c = clock()
    items = prepare(vocabulary(src, forecasts), u, q)
    d = clock()
    work = np.zeros((len(opts), len(CAPS), len(ed)), np.uint8)
    steps = []
    for k, (name, rule) in enumerate(opts.items()):
        masks, log = present(items, rule)
        work[k][:, src.order] = masks
        for row in log:
            steps.append(dict(split=split, book=bid, method=name, **row))
    f = clock()
    packed = np.packbits(work, axis=2, bitorder="little")
    display = prior.open_masks(packed, ed, opts, old)
    if not pilot:
        table = contracts(split, bid, ed, display, opts, src)
    else:
        table = []
    statistics = dict(
        split=split,
        book=bid,
        chapters=len(p) - 1,
        units=len(ed),
        words=int(ed.costs.sum()),
        source=sha256(ed.text.encode()).hexdigest(),
        policies=len(opts),
        bytes_each=packed[0].nbytes,
        sha=sha256(packed.tobytes()).hexdigest(),
        directions=digest(archive_file) if not pilot else "",
        inputs=b - a,
        save=c - b,
        prepare=d - c,
        write=f - d,
        check=clock() - f,
    )
    return packed, statistics, table, steps


def pilot():
    from .voice_fit import restore, setup

    trained = restore(HOME / "pilot.npz")
    resources = setup()
    opts = validation()
    opts.update(evaluation("balance_backward_50_100", "own_forward_50_100"))
    for bid in ("20", "1404"):
        ed = load("train", bid)
        meta = json.loads(location("train", bid, "src").with_suffix(".json").read_bytes())
        _, stats, _, steps = predict("train", bid, ed, meta, resources, trained, opts, {}, True)
        print(
            bid,
            stats["policies"],
            max(r["error"] for r in steps),
            max(r["violation"] for r in steps),
            max(r["duality"] for r in steps),
            stats["write"],
            flush=True,
        )


def main(split):
    from .voice_fit import fitted, setup

    check_seals("VOICE-ARRAYS", "VOICE-FIT")
    path = output(split)
    ensure(not path.exists())
    trained = fitted()
    resources = setup()
    opts = menu(split)
    encoded = {
        v["book"]: v
        for v in records("voice_encoding")
        if v["split"] == split and v["kind"] == "src"
    }
    positions = {}
    costs = []
    contract = []
    logs = []
    start = clock()
    with archive(split) as (books, restore):
        ensure(set(books) == set(encoded))
        for bid in books:
            ed = load(split, bid)
            old = restore(bid, ed)
            data, stats, rows, steps = predict(
                split, bid, ed, encoded[bid], resources, trained, opts, old
            )
            ensure(stats["source"] == books[bid]["source"])
            positions[bid] = data
            costs.append(stats)
            contract.extend(rows)
            logs.extend(steps)
            print(
                split,
                bid,
                len(costs),
                round(clock() - start, 3),
                max(v["error"] for v in steps),
                max(v["violation"] for v in steps),
                flush=True,
            )
    ensure(len(positions) == (19 if split == "val" else 15))
    np.savez_compressed(path, **positions)
    prefix = "voice_" + split + "_"
    write(prefix + "cost", costs)
    write(prefix + "rounds", logs)
    store_csv(RESULTS / (prefix + "contract.csv.gz"), contract)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"], ["pilot"]))
    check_seals(
        "VOICE-PLAN",
        "VOICE-ENCODER",
        "VOICE-FIT-PLAN",
        "VOICE-FIT-CODE",
        "VOICE-MENU",
        "VOICE-BALANCE",
        "VOICE-WRITER",
        "DISTINCTION-WRITER",
        "DISTINCTION-SIGNALS",
    )
    if sys.argv[1] == "pilot":
        pilot()
    else:
        main(sys.argv[1])
