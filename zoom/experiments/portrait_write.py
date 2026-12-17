"""Produce all three reading levels from the source edition and a frozen term model."""

from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.data import OUT
from src.landmarks import Dictionary
from src.portrait import CAPS, METHODS, Chapter, ensure, rival_table
from src.velocity_store import check_seals

from .common import write
from .story_data import ids, load

TARGET = OUT / "portrait-positions.npz"
SPLITS = ("val", "test")


def make_terms(ed, ranges):
    texts = ed.units()
    index = Dictionary.build([" ".join(texts[a:b]) for a, b in ranges])
    return index, texts


def runs(ed, which):
    parts = ed.excerpts(which)
    for item in parts:
        ensure(item["text"] == ed.text[item["start"] : item["end"]])
    return " ".join(x["text"] for x in parts), len(parts)


def positions(blob, ed, ranges):
    # Store one bit per unit and level, including the control that restarts.
    bits = np.unpackbits(blob, axis=2, bitorder="little")
    ensure(
        bits.shape[:2] == (len(METHODS), len(CAPS))
        and 0 <= bits.shape[-1] - len(ed) < 8
        and not bits[:, :, len(ed) :].any()
    )
    bits = bits[:, :, : len(ed)].astype(bool)
    allowed = np.zeros(len(ed), bool)
    for a, b in ranges:
        allowed[a:b] = True
        ensure(np.all(bits[:, :, a:b] @ ed.costs[a:b] <= np.array(CAPS)))
    ensure(not bits[:, :, ~allowed].any())
    for k, method in enumerate(METHODS):
        if method != "restart":
            ensure(np.all(bits[k, :-1] <= bits[k, 1:]))
    return bits


def compile_volume(ed, split, bid, model):
    ranges = [(a, b) for a, b, yes in ed.ranges if yes]
    if len(ranges) < 2:
        return None, [], []
    mark = clock()
    d, units = make_terms(ed, ranges)
    table_start = clock()
    pred = model(d)
    table = rival_table(d, pred)
    prep = clock()
    index = np.zeros((len(METHODS), len(CAPS), len(ed)), np.uint8)
    had = np.zeros((len(METHODS), len(CAPS), len(ranges)), int)
    loss = np.zeros_like(had)
    mean = np.zeros_like(had, dtype=float)
    worst = np.zeros_like(mean)
    pieces = np.zeros_like(had)
    error = np.zeros_like(mean)
    seconds = np.zeros(len(METHODS))
    features = 0.0
    for j, (a, b) in enumerate(ranges):
        start = clock()
        chapter = Chapter.from_text(
            d, table, pred, j, units[a:b], ed.costs[a:b], int(bid) * 1000 + j
        )
        features += clock() - start
        for k, method in enumerate(METHODS):
            start = clock()
            paths = list(chapter.path(method))
            seconds[k] += clock() - start
            keep = set()
            for s, (ix, data) in enumerate(paths):
                sel = [a + h for h in ix]
                index[k, s, sel] = 1
                text, n = runs(ed, sel)
                count = len(text.split())
                ensure(count == data["words"] and count <= CAPS[s])
                had[k, s, j] = count
                loss[k, s, j] = int(ed.costs[sorted(keep - set(sel))].sum())
                mean[k, s, j] = data["overlap"]
                worst[k, s, j] = data["largest"]
                error[k, s, j] = data["gap"]
                pieces[k, s, j] = n
                keep = set(sel)
    coding = clock()
    store = np.packbits(index, axis=2, bitorder="little")
    restored = positions(store, ed, ranges)
    ensure(np.array_equal(restored, index))
    end = clock()
    meta = dict(
        split=split,
        book=bid,
        chapters=len(ranges),
        units=len(ed),
        words=int(ed.costs.sum()),
        chapter_words=int(sum(ed.costs[a:b].sum() for a, b in ranges)),
        records=len(d.keys),
        terms=len(d.index),
        dictionary=table_start - mark,
        estimate=prep - table_start,
        features=features,
        selections=seconds.sum(),
        spans=coding - prep - features - seconds.sum(),
        coding=end - coding,
        total=end - mark,
        bytes_per_method=store[0].nbytes,
        source=sha256(ed.text.encode()).hexdigest(),
        positions=sha256(store.tobytes()).hexdigest(),
    )
    rows = []
    for k, method in enumerate(METHODS):
        for s, cap in enumerate(CAPS):
            row = dict(
                split=split,
                book=bid,
                method=method,
                slot=s,
                cap=cap,
                chapters=len(ranges),
                words=had[k, s].mean(),
                blank=int((had[k, s] == 0).sum()),
                lost=int(loss[k, s].sum()),
                runs=pieces[k, s].mean(),
                overlap=mean[k, s].mean(),
                hardest=worst[k, s].mean(),
                audit=error[k, s].max(),
                all_levels=seconds[k],
            )
            rows.append(row)
    return store, [meta], rows


def main():
    from .address_data import Estimate

    check_seals("PORTRAIT-PLAN", "PORTRAIT-WRITER")
    model = Estimate()
    packed = {}
    details = []
    costs = []
    for split in SPLITS:
        for bid in ids(split):
            ed = load(split, bid)
            a, b, c = compile_volume(ed, split, bid, model)
            if a is None:
                continue
            packed[f"{split}_{bid}"] = a
            costs.extend(b)
            details.extend(c)
            print(split, bid, b[0]["chapters"], round(b[0]["total"], 3), flush=True)
    ensure(packed and not TARGET.exists())
    np.savez_compressed(TARGET, **packed)
    with np.load(TARGET) as f:
        ensure(
            tuple(f) == tuple(packed) and all(np.array_equal(v, f[k]) for k, v in packed.items())
        )
    write("portrait_cost", costs)
    write("portrait_views", details)


if __name__ == "__main__":
    main()
