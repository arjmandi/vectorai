"""Fit population only. No weights or outcomes from development or test books."""

import sys
import time
import numpy as np
import torch

from src.edge_data import digest
from src.fragment_rank import marks, sample
from src.role_features import M, HOME, WRITERS
from src.vertex_data import titles

from .common import write
from .role_views import View, Writers, check, samples_file
from .volume_data import gold


def example(b, models, pilot=False):
    if b not in titles("train"):
        raise ValueError("Check sampling scope")
    book = View(b, models)
    keep, hit, n = marks(gold(b), book.ids)
    a, c, w = sample(hit, seed=7231 + 17 * b)
    idx = keep[a] * M + c
    rows = dict(base=book.static[idx], y=hit[a, c].astype("i"), weight=w)
    if rows["y"].sum() != hit.sum() or len(set(idx)) != len(idx):
        raise ArithmeticError("Sampling error")
    details = []
    for key in WRITERS:
        x, widths, _, bill = book.features(key, idx)
        if "widths" in rows:
            np.testing.assert_array_equal(rows["widths"], widths)
        rows["widths"] = np.asarray(widths)
        if key in rows or x.shape != (len(idx), 70) or rows["base"].shape != (len(idx), 90):
            raise ValueError("Check feature names and widths")
        rows[key] = x
        details.append(bill)
    file = samples_file(b)
    if not pilot:
        stage = file.with_suffix(".stage.npz")
        np.savez(stage, **rows)
        stage.replace(file)
    return dict(
        **book.info,
        mapped=len(keep),
        visible=int(hit.sum()),
        required=int(n.sum()),
        full=int((hit.sum(1) == n).sum()),
        examples=len(a),
        mass=float(w.sum()),
        sha256="" if pilot else digest(file),
    ), details


def main(pilot=False):
    check("train")
    torch.set_num_threads(1)
    HOME.mkdir(exist_ok=True, parents=True)
    t = time.perf_counter()
    models = Writers()
    bank = []
    measures = []
    for b in (0,) if pilot else titles("train"):
        row, times = example(b, models, pilot)
        bank.append(row)
        measures.extend(times)
        print(b, row["visible"], row["examples"], round(time.perf_counter() - t, 3), flush=True)
    if pilot:
        print(bank, measures)
    else:
        write("role_train", bank)
        write("role_train_features", measures)


if __name__ == "__main__":
    main("--pilot" in sys.argv)
