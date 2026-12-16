"""Change only values at fixed keys and masses, on four explicit training stories."""

import argparse
import csv

import mlx.core as mx

from src.folio_data import FOLDER, ROOT
from src.folio_handles import references
from src.seam_first import aggregate, evaluate
from src.seam_fit import build


def main():
    from mlx_lm.utils import load_model

    from experiments.generate import check

    p = argparse.ArgumentParser()
    p.add_argument("device", choices=("cpu", "gpu"))
    args = p.parse_args()
    check()
    mx.set_default_device(getattr(mx, args.device))
    mx.set_cache_limit(96 * 1024**2)
    mx.random.seed(398970)
    model, _ = load_model(FOLDER, lazy=True)
    records = []
    for ref in references("train")[:4]:
        print("writing", ref.article, flush=True)
        full, memory = build(model, ref.open())
        if full.key.dtype != mx.bfloat16 or full.key.shape[0] != 8:
            raise ValueError("Check reference weights")
        print("reading", ref.article, flush=True)
        records.extend(evaluate(model, ref.article, full, memory, ref.requests()["tails"]))
        print("done", ref.article, mx.get_peak_memory(), flush=True)
        del full, memory
    summary = aggregate(records)
    for r in summary:
        if r["groups"] != 32 or r["n"] != 25344:
            raise ValueError("Incomplete panel")
        print(r["method"], r["relative"], r["integrated"], flush=True)
    for name, rows in [("first", records), ("first_pool", summary)]:
        with (ROOT / "results" / f"seam_{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
