"""Lock every candidate response on the two policy-design sets, without labels."""

import argparse
import csv
from time import perf_counter

import mlx.core as mx
import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.outside_data import HOME, KINDS, STAGES, WIDTHS
from src.outside_io import COLS, char_positions, checkpoint, estimate, load
from src.outside_model import BASE, base, storage
from src.outside_set import Study, source
from src.vertex_study import verify

from .common import write
from .outside_fit import inputs

READERS = ("original", *KINDS)
CALIBRATE = ("tune", "check")


def file(panel, kind, width):
    if panel not in ("tune", "check", "test", "adv") or kind not in READERS or width not in WIDTHS:
        raise ValueError("Check task")
    return HOME / f"read-{panel}-{kind}-{width}.npz"


def records(stem):
    with (RESULTS / f"outside_{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def chosen(kind):
    if kind == "original":
        w, frozen = base("plain")
        return storage(w, mx.float16), frozen, 0, BASE
    verify("OUTSIDE-" + kind.upper() + ".sha256")
    (row,) = records("selected_" + kind)
    epoch = int(row["epoch"])
    sha = digest(checkpoint(kind, epoch))
    if row["kind"] != kind or row["sha256"] != sha:
        raise ValueError("Bad snapshot")
    w, frozen = base(kind)
    return load(kind, epoch, w), frozen, epoch, sha


def read(study, panel, slots, kind, width, w, frozen, epoch, sha):
    mode = WIDTHS.index(width)
    pairs = np.arange(len(study.frame.j))
    q, _, size = study.frame.dimensions(pairs, width)
    start = perf_counter()
    orig = kind == "original"
    scores, padded = estimate(
        study, w, frozen, "plain" if orig else kind, pairs, mode, all_exits=not orig
    )
    before = perf_counter() - start
    # The untrained side head of the original network may never influence a choice.
    if orig:
        scores = scores[:, :, :5].copy()
    stages = (12,) if orig else STAGES
    fields = 5 if orig else len(COLS)
    if scores.shape != (len(pairs), len(stages), fields):
        raise ArithmeticError("Wrong number of exits or scores")
    offset = study.starts[:, mode, None]
    if np.any(
        (scores[:, :, 0] < offset)
        | (scores[:, :, 1] > offset + size[:, None])
        | (scores[:, :, 1] - scores[:, :, 0] > 30)
    ):
        raise ArithmeticError("Out-of-crop quote")
    a, b = char_positions(study, pairs, scores, slots)
    if np.any(a < 0) or np.any(a >= b):
        raise ArithmeticError("Invalid address")
    path = file(panel, kind, width)
    temp = path.with_suffix(".stage.npz")
    np.savez(temp, starts=a, ends=b, scores=scores)
    temp.replace(path)
    return dict(
        panel=panel,
        kind=kind,
        width=width,
        exits=len(stages),
        columns=scores.shape[-1],
        epoch=epoch,
        model=sha,
        pairs=len(pairs),
        tokens=int((q + size + 3).sum()),
        padded=padded,
        seconds=before,
        bytes=path.stat().st_size,
        sha256=digest(path),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=READERS)
    kind = parser.parse_args().kind
    for name in ("GPU", "READ-CODE", "PRICE"):
        verify(f"OUTSIDE-{name}.sha256")
    inputs(CALIBRATE)
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(240 * 1024**2)
    w, frozen, epoch, sha = chosen(kind)
    rows = []
    for panel in CALIBRATE:
        study = Study.load((panel,), supervised=False)
        if study.targets is not None or len(study.frame.j) != 3072 * 8:
            raise ValueError("Unexpected calibration sample")
        with np.load(source(panel, "doc")) as f:
            slots = f["slots"]
        for width in WIDTHS:
            row = read(study, panel, slots, kind, width, w, frozen, epoch, sha)
            print(
                kind,
                panel,
                width,
                row["tokens"],
                row["padded"],
                round(row["seconds"], 2),
                flush=True,
            )
            rows.append(row)
        del study
        mx.clear_cache()
    write("outside_read_" + kind, rows)


if __name__ == "__main__":
    main()
