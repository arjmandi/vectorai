"""Seal the learned offers on development checks, before asking for full-teacher influence."""

import csv
import sys
import time
from collections import defaultdict

import mlx.core as mx
import numpy as np

from src.data import RESULTS
from src.maple import Selector, forecast
from src.maple_data import CHECKPOINT, HOME, NAMES, Memory, digest, heldout
from src.maple_eval import ALL, LEARNED, difference, fill, offer, thresholds
from src.net import Net
from src.rowan import LEVELS, TEMP, channels, check, retain, scores
from src.rowan_field import reference, shortened
from src.velocity_store import check_seals

from .common import write


def model(pilot=False):
    key = "pilot" if pilot else "fit"
    file = HOME / "pilot.safetensors" if pilot else CHECKPOINT
    with (RESULTS / f"maple_{key}.csv").open() as f:
        rows = list(csv.DictReader(f))
    chosen = min(rows, key=lambda r: float(r["value"]))
    check(chosen["sha256"] == digest(file) == rows[-1]["sha256"])
    network = Selector()
    network.load_weights(str(file))
    network.eval()
    mx.eval(network.parameters())
    return network


def plan_file(pilot):
    return HOME / ("dry.npz" if pilot else "check.npz")


def plan(pilot):
    bank = heldout(pilot)
    net = model(pilot)
    memory = Memory.load(bank)
    stopwatch = time.perf_counter()
    pos = bank.ptr - np.arange(len(bank.ptr))
    data = np.full((pos[-1], len(NAMES)), np.nan, "f")
    for ix in bank.order(64, 10000000):
        arg = memory.inputs(bank.ask[ix], bank.addr[ix])
        probabilities = forecast(net, arg)
        i, j = np.nonzero(arg[-1])
        data[pos[ix[i]] + j] = probabilities[i, j]
    check(
        np.isfinite(data).all()
        and np.max(np.abs(np.add.reduceat(data, pos[:-1], axis=0) - 1)) < 0.0002
    )
    elapsed = time.perf_counter() - stopwatch
    record = dict(ask=bank.ask, addr=bank.addr, ptr=pos, pred=data)
    target = plan_file(pilot)
    if target.exists():
        with np.load(target) as f:
            check(all(np.array_equal(f[k], v) for k, v in record.items()))
    else:
        np.savez(target, **record)
    row = dict(
        pairs=len(bank.ask),
        positions=len(data),
        channels=len(NAMES),
        seconds=elapsed,
        sha256=digest(target),
    )
    write("maple_dry_offers" if pilot else "maple_offers", [row])
    print(row, flush=True)


def outcomes(net, bank, ix, pred, pos):
    pack = bank.batch(ix)
    valid = np.arange(pack.length.max()) < pack.length[:, None]
    idx = pos[ix, None] + np.where(valid, np.arange(valid.shape[1]), 0)
    forecast = fill(pack, pred[idx] * valid[:, :, None])
    estimated = offer(forecast)
    check(tuple(estimated) == LEARNED)
    _, full, attention, g = reference(net, pack)
    channel = channels(g, attention, pack.doc)
    true = scores(pack, full, channel, bank.random(ix, pack))
    offers = {**estimated, **{"teacher_" + k: v for k, v in true.items()}}
    check(tuple(offers) == ALL)
    z = np.where(pack.doc[:, :, None], full.astype(float) / TEMP, -np.inf)
    p = np.exp(z - z.max(1, keepdims=True))
    truth = np.concatenate((p / p.sum(1, keepdims=True), channel), axis=2)
    for name, value in zip(NAMES, difference(truth, forecast, pack.doc), strict=True):
        yield "field", name, 0.50, value
    answer = pack.choose(full)
    for level in LEVELS:
        for name, value in offers.items():
            keep = retain(value, pack.doc, level)
            output = shortened(net, pack, keep)
            picked = pack.choose(output, keep)
            yield "reader", name, level, thresholds(keep, pack, answer, picked)


def grade(pilot):
    bank = heldout(pilot)
    file = plan_file(pilot)
    with (RESULTS / ("maple_dry_offers.csv" if pilot else "maple_offers.csv")).open() as f:
        (receipt,) = list(csv.DictReader(f))
    check(receipt["sha256"] == digest(file))
    with np.load(file) as f:
        check(np.array_equal(f["ask"], bank.ask) and np.array_equal(f["addr"], bank.addr))
        pred = f["pred"]
        pos = f["ptr"]
    net = Net("reader", mx.float32)
    cells = defaultdict(lambda: defaultdict(float))
    start = time.perf_counter()
    n = 0
    for j, ix in enumerate(bank.order(24, 1200000)):
        for phase, name, level, values in outcomes(net, bank, ix, pred, pos):
            table = np.column_stack(list(values.values())).astype(float)
            check(len(table) == len(ix) and np.isfinite(table).all())
            for i, vector in enumerate(table):
                k = (
                    phase,
                    name,
                    level,
                    int(bank.title[ix[i]]),
                    "source" if ix[i] % 2 == 0 else "rival",
                )
                cell = cells[k]
                cell["pairs"] += 1
                for field, v in zip(values, vector, strict=True):
                    cell[field] += v
        n += len(ix)
        if j % 5 == 0:
            print("graded", j, n, len(bank.ask), time.perf_counter() - start, flush=True)
    check(n == len(bank.ask))
    for phase in ("field", "reader"):
        rows = [
            dict(method=name, resolution=level, article=k, role=role, **cell)
            for (p, name, level, k, role), cell in sorted(cells.items())
            if p == phase
        ]
        write(("maple_dry_" if pilot else "maple_check_") + phase, rows)
    print("verified", n, time.perf_counter() - start, flush=True)


def run(phase):
    check_seals(
        "ROWAN-CORE",
        "ROWAN-FIELD",
        "MAPLE-PLAN",
        "MAPLE-DATA",
        "MAPLE-CORE",
        "MAPLE-FIT-CODE",
        "MAPLE-CHECK-CODE",
    )
    if phase == "pilot":
        check_seals("MAPLE-PILOT")
        plan(True)
        grade(True)
    elif phase == "plan":
        check_seals("MAPLE-FIT")
        plan(False)
    elif phase == "grade":
        check_seals("MAPLE-FIT", "MAPLE-OFFERS")
        grade(False)
    else:
        raise ValueError("Check phase")


if __name__ == "__main__":
    run(sys.argv[1])
