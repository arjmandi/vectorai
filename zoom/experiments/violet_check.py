"""Verify the forecast bound on exact integer weights and every feasible reply set."""

import csv
from collections import Counter
from random import Random

import numpy as np

from src.anemone import valid
from src.aster import Labels
from src.velocity_store import ROOT, check_seals
from src.violet import PRICES, Reader, payment, signatures

from .aster_check import channels, screen


def example(rng, n, obs, worlds, seed):
    frames = tuple(screen(n, rng) for _ in range(6))
    v = Labels.make(frames)
    weights = np.array([rng.randint(0, 100) for _ in obs])
    if not weights.any():
        weights[0] = 1
    mass = signatures(v.runs, np.asarray(obs), weights)
    r = Reader(v, mass, seed)
    observations = {}
    for mask in worlds:
        z = sum(1 << i for i, x in enumerate(v.runs) if mask >> obs.index(x) & 1)
        grades = [int(any(mask >> obs.index(x) & 1 for x in f)) for f in frames]
        target = tuple(grades[i] - grades[i + 3] for i in range(3))
        valid(z not in observations or observations[z] == target)
        observations[z] = target
    records = []
    for tag, price in PRICES.items():
        base = forecast = 0
        if r.needed((0, 0)):
            _, forecast, base = r.plan((0, 0), price)
        bill = 0
        revised = 0
        exhausted = 0
        for z, target in observations.items():

            def ask(x, z=z):
                return z >> v.runs.index(x) & 1

            reply = r.run(tag, ask)
            valid(reply.delta == target)
            valid(reply.base == base and reply.forecast == forecast)
            bill += mass.get(z, 0) * payment((len(reply.probes), reply.words), price)
            if reply.exhausted:
                valid(z not in mass)
                exhausted += 1
            for key in r.orders:
                static, items = r.execute((0, 0), key, ask)
                count, words = r.simulate((0, 0), key, z)
                valid(
                    static == target
                    and count == len(items)
                    and words == sum(r.length[j] for j in items)
                )
            revised += 1
        valid(bill <= forecast <= base)
        records.append(
            dict(
                trials=1,
                cases=revised,
                exhausted=exhausted,
                forecast_gain=int(base > forecast),
                further_gain=int(forecast > bill),
                base=base,
                forecast=forecast,
                price=bill,
            )
        )
    return records


def main():
    check_seals("VIOLET-PLAN", "VIOLET-CORE", "ASTER-CORE", "ANEMONE-CORE")
    rng = Random(7455)
    rows = []
    for n in range(1, 5):
        obs, worlds = channels(n)
        stats = [Counter() for tag in PRICES]
        for j in range(128):
            for d, t in zip(stats, example(rng, n, obs, worlds, 398 + j), strict=True):
                d.update(t)
        for tag, q in zip(PRICES, stats, strict=True):
            rows.append(dict(words=n, unit=tag, **q))
            print(n, tag, q["cases"], q["forecast_gain"], q["further_gain"], flush=True)
    with (ROOT / "results/violet_exact.csv").open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
