"""Replay the three grouping prices at two precisions and with two physical orders."""

from time import perf_counter

import mlx.core as mx
import numpy as np

from src.folio_data import ROOT, digest
from src.folio_handles import references
from src.folio_run import device, table
from src.match_drift import NAMES, audit, compare, difference, double, study
from src.match_menu import pilot
from src.match_order import DEFAULT, LAYOUTS, read
from src.match_pack import read as existing
from src.match_run import prepare

from .match_trial import verify_files


def check_seals(*names):
    verify_files("pilot")
    for name in names:
        for record in (ROOT / f"MATCH-{name}.sha256").read_text().splitlines():
            sha, path = record.split()
            if digest((ROOT / path).read_bytes()) != sha:
                raise ArithmeticError("Changed input " + path)


def run(net, pair):
    t0 = perf_counter()
    menu = [x for x in pilot() if x.name in NAMES]
    if pair.split != "train" or pair.article != 0:
        raise ValueError("This diagnostic is for the first training story only")
    mx.clear_cache()
    frames, native, meta = prepare(
        net, pair.open(), menu, 512, dict(chunk=512, limit=128, dual=True)
    )
    memories = {k: frames[k].banks for k in NAMES}
    stats = []
    for i, b in enumerate(frames["full"].banks):
        rows = audit([bank[i] for bank in memories.values()], b)
        stats.extend(dict(layer=i, **r) for r in rows)
    table("drift_values", stats)
    del frames, native
    print(
        "audited",
        len(stats),
        round(perf_counter() - t0, 3),
        meta["methods"][NAMES[0]]["fallbacks"],
        max(t["value_max"] for t in stats),
        flush=True,
    )
    tails = pair.requests()["tails"]
    if len(tails) != 18:
        raise ValueError("Wrong question set")
    values = {}
    repeat = []
    for layout in LAYOUTS:
        for name, banks in memories.items():
            output = np.stack([double(read(net, banks, q, layout)) for q in tails])
            values[layout, name] = output
            if layout == DEFAULT:
                canonical = np.stack([double(existing(net, banks, q)) for q in tails])
                repeat.append(
                    dict(
                        layout=layout.name,
                        group=name,
                        contrast="replay",
                        **difference(canonical, output),
                    )
                )
            print(
                layout.name,
                name,
                round(perf_counter() - t0, 3),
                difference(values[layout, NAMES[0]], output)["max_abs"],
                flush=True,
            )
    summary = repeat + compare(values)
    table("drift_orders", summary)
    base = values[DEFAULT, NAMES[0]]
    j = np.abs(base - values[DEFAULT, NAMES[1]]).max(axis=1).argmax()
    local = study(net, memories, tails[j], base[j])
    table("drift_layers", local)
    largest = max(row["max_scaled"] for row in local if row["layout"].endswith("32"))
    print("sampled", len(local), largest, round(perf_counter() - t0, 3), flush=True)
    if largest > 1e-4 or any(t["unequal"] for t in repeat):
        raise ArithmeticError("Investigate precision or repeatability before resuming the pilot")


def main():
    check_seals("DRIFT-PLAN", "DRIFT-CODE")
    net, _ = device()
    run(net, references("train")[0])


if __name__ == "__main__":
    main()
