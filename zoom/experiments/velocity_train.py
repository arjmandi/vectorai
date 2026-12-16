"""Record training trajectories. The writer never receives question tokens."""

import argparse
from time import perf_counter

import mlx.core as mx

from src.folio_build import timed
from src.folio_handles import references, trial
from src.folio_reader import prefill
from src.folio_run import device, table
from src.velocity_store import HOME, check_seals, identify, paths, read, save
from src.velocity_trace import arrays, check, inspect, trajectory


def acquire(net, ref, opening=0.0, short=False, location=HOME, chunk=512):
    _, meta = paths(ref, short, location)
    layers = len(net.layers)
    hidden = net.args.hidden_size
    book = trial(ref, 384) if short else ref.open()
    if meta.exists():
        info, data = read(ref, short, location)
        tails = ref.requests()["tails"]
        if short:
            tails = [v[:48] for v in tails[:2]]
        expected = identify(ref, short, book, tails)
        if any(info[k] != v for k, v in expected.items()) or info["chunk"] != chunk:
            raise ArithmeticError("Implementation or source changed")
        if inspect(data, len(tails), layers, hidden) != (info["error"], info["changed"]):
            raise ArithmeticError("Record check changed")
        return info
    start = perf_counter()
    mx.clear_cache()
    mx.reset_peak_memory()
    banks, writer = timed(prefill, net, book.prefix, chunk)
    req = ref.requests()
    if req["free"] != book.prefix[:8]:
        raise ArithmeticError("Mismatched prefix")
    tails = req["tails"]
    if short:
        tails = [v[:48] for v in tails[:2]]
    observed, elapsed = timed(lambda: arrays([trajectory(net, banks, v) for v in tails]))
    (diff, count), replay = timed(check, net, banks, tails[0], observed["final"][0])
    error, changed = inspect(observed, len(tails), layers, hidden)
    if max(error, diff) > 0.5:
        raise ArithmeticError(f"Investigate readouts {error} {diff}")
    info = dict(
        **identify(ref, short, book, tails),
        chunk=chunk,
        layers=layers,
        hidden=hidden,
        startup=opening,
        write=writer,
        trace=elapsed,
        verify=replay,
        elapsed=perf_counter() - start,
        error=error,
        changed=changed,
        drift=diff,
        other=count,
        peak=mx.get_peak_memory(),
    )
    return save(ref, short, info, observed, location)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", choices=range(1, 119), type=int, default=118)
    opt = parser.parse_args()
    check_seals(
        "VELOCITY-PLAN",
        "VELOCITY-LAW",
        "VELOCITY-TRAIN-PLAN",
        "VELOCITY-TRAIN-CODE",
        "FOLIO-INPUTS",
        "FOLIO-SERVICE-CODE",
        "FOLIO-READ-CODE",
        "FOLIO-INPUT-CODE",
        "SPINE-STATE-CODE",
    )
    cohort = references("train")
    net, opening = device()
    warm = acquire(net, cohort[0], opening, True)
    _, _ = read(cohort[0], True)
    table("velocity_warm", [warm])
    print("warm", round(warm["elapsed"], 3), warm["error"], warm["changed"], flush=True)
    records = []
    for item in cohort[: opt.until]:
        m = acquire(net, item, opening)
        records.append(m)
        print(
            item.article,
            m["n"],
            round(m["write"], 3),
            round(m["trace"], 3),
            m["error"],
            m["changed"],
            m["drift"],
            m["other"],
            m["peak"],
            flush=True,
        )
    if opt.until == len(cohort):
        if sum(v["n"] for v in records) != 2000:
            raise ArithmeticError("Missing request")
        table("velocity_train", records)


if __name__ == "__main__":
    main()
