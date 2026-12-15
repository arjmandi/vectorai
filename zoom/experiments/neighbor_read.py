"""Build numerical traces, choose the fixed thresholds and replay every test request."""

import csv
import sys
import time

import numpy as np

from src.data import CACHE, RESULTS
from src.edge_data import digest
from src.last import CUTS, proportional
from src.last_live import Coarse, Fine, query
from src.neighbor import (
    FIRST,
    calibrate,
    choose,
    make,
    plans,
    ranking,
    score,
    trace,
    unique,
    validate,
)
from src.vertex_data import TOTAL, load, questions, titles
from src.vertex_study import folder, read_csv, verify

from .common import write
from .last_kernel import atlas, read_record

HOME = CACHE / "neighbors"


def csv_rows(part):
    with (RESULTS / f"neighbor_{part}.csv").open() as f:
        return list(csv.DictReader(f))


def verify_menu(split):
    if split not in ("val", "test"):
        raise ValueError("Check evaluation stage")
    for name in (
        "NEIGHBORS",
        "NEIGHBORS-MENU",
        "NEIGHBORS-READ",
        "LAST-PRICES",
        "LAST-PICK",
        "VERTICES-CHOICES" if split == "val" else "VERTICES-TEST-READ",
        f"VERTICES-{split.upper()}-READY",
        f"VERTICES-{split.upper()}_ASK",
    ):
        verify(name + ".sha256")
    with (RESULTS / "last_prices.csv").open() as f:
        (rate,) = [
            float(r["price"])
            for r in csv.DictReader(f)
            if (r["target"], r["alpha"], r["rule"]) == ("rate12", "0.01", "factor")
        ]
    if tuple(proportional(65535, k, rate) for k in CUTS) != FIRST:
        raise ValueError("Different initial sizes")
    with (RESULTS / "last_pick.csv").open() as f:
        (chosen,) = [int(r["setting"]) for r in csv.DictReader(f) if r["group"] == "compact"]
    if chosen != 8:
        raise ValueError("Changed sign kernel")
    if split == "test":
        verify("NEIGHBORS-CHOICES.sha256", ("results/neighbor_choices.csv",))


def path(phase, b):
    return HOME / f"{phase}-{b}.npz"


def store(phase, b, values):
    fn = path(phase, b)
    temp = fn.with_suffix(".stage.npz")
    np.savez_compressed(temp, **values)
    temp.replace(fn)
    with np.load(fn, allow_pickle=False) as d:
        if set(d.files) != set(values):
            raise ArithmeticError("Incomplete trace")
        for key in values:
            np.testing.assert_array_equal(values[key], d[key])
    return digest(fn)


def previous(b, split):
    receipt = next(r for r in read_csv(split + "_ranks") if int(r["book"]) == b)
    p = folder(b) / "orders.npz"
    if receipt["orders"] != digest(p) or digest(questions(b)) != receipt["questions"]:
        raise ValueError("Changed inputs")
    with np.load(p, allow_pickle=False) as x:
        return x["word_gradient_1" if split == "val" else "word"], x["rate12"]


def run(b, phase, shared, asks):
    split = "test" if phase == "test" else "val"
    q = load(b, "ask")
    base, prior = previous(b, split)
    raw = read_record(b, split, "rate12", shared)
    coarse = Coarse(read_record(b, split, "word", shared))
    fine = Fine(raw, 8)
    reader = make(raw)
    widths = np.diff(raw.index.ends).astype("<u2")
    n, g = len(q), len(widths)
    if n != len(base) or g < max(FIRST) or g > 65535:
        raise ValueError("Check dimensions")
    if reader.size() != fine.reader.size():
        raise ValueError("Different record charges")
    rows = []
    for x in q:
        z = query(x)
        cheap = ranking(coarse.full(z))
        prepared = fine.prepare(z)
        full = prepared.read(fine.all)
        rich = ranking(full)
        top = rich[:32]
        idx = np.empty(g, "i")
        idx[cheap] = np.arange(1, g + 1)
        last = np.maximum.accumulate(idx[top])[np.asarray(CUTS) - 1]
        sim = trace(reader, cheap[: max(FIRST)], prepared)
        need = sim.need(rich[:97], full)
        block = dict(
            raw=need,
            first=cheap[:32].astype("<u2"),
            truth=top.astype("<u2"),
            last=last.astype("<u2"),
            widths=widths[cheap],
        )
        if asks:
            order, work = score(sim, asks)
            block.update(orders=order.astype("<u2"), work=work)
        rows.append(block)
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if asks:
        valid, enough = validate(
            data["work"], data["orders"], data["truth"], data["raw"], asks, data["widths"]
        )
        data.update(valid=valid, enough=enough)
    filehash = store(phase, b, data)
    receipt = dict(
        book=b,
        n=n,
        groups=g,
        edges=int(widths.sum()),
        types=len(fine.centers),
        markers=0 if fine.marker is None else len(fine.marker),
        word=coarse.size,
        fine=fine.size,
        trained=digest(questions(b)),
        count=len(asks),
        changed_first=int((data["first"] != base).any(1).sum()),
        changed_authority=int((data["truth"] != prior).any(1).sum()),
        sha256=filehash,
    )
    if phase == "val":
        with np.load(path("prices", b), allow_pickle=False) as v:
            for k in v.files:
                np.testing.assert_array_equal(data[k], v[k])
    return data["raw"], data.get("work"), receipt


def main(phase):
    now = time.perf_counter()
    if phase not in ("prices", "val", "test"):
        raise ValueError("Unknown stage")
    split = "test" if phase == "test" else "val"
    verify_menu(split)
    HOME.mkdir(exist_ok=True, parents=True)
    if phase == "prices":
        asks = ()
    elif phase == "val":
        verify("NEIGHBORS-PRICES.sha256", ("results/neighbor_prices.csv",))
        menu = csv_rows("prices")
        asks = plans(menu)
        for r in csv_rows("prices_records"):
            if digest(path("prices", int(r["book"]))) != r["sha256"]:
                raise ValueError("Changed calibration record")
    else:
        asks = unique(csv_rows("choices"))
    shared = atlas()
    rows, values, needs = [], [], []
    for b in titles(split):
        raw, work, receipt = run(b, phase, shared, asks)
        rows.append(receipt)
        needs.append(raw)
        if work is not None:
            values.append(work)
        print(
            phase,
            b,
            len(raw),
            len(asks),
            receipt["changed_authority"],
            round(time.perf_counter() - now, 3),
            flush=True,
        )
    if (
        sum(r["n"] for r in rows) != TOTAL[split][0]
        or sum(r["groups"] for r in rows) != TOTAL[split][1]
    ):
        raise ArithmeticError("Unexpected requests or editions")
    write(f"neighbor_{phase}_records", rows)
    if phase == "prices":
        menu = calibrate(np.concatenate(needs))
        write("neighbor_prices", menu)
    elif phase == "val":
        costs, selected = choose(menu, np.concatenate(values))
        write("neighbor_costs", costs)
        write("neighbor_choices", selected)
        for r in selected[:6]:
            print(r, flush=True)
    print("complete", phase, round(time.perf_counter() - now, 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
