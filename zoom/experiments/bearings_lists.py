"""A label-free, all-position search. Archive only small inventories and numerical ranks."""

import sys
import time

import numpy as np

from src.bearings import TIED
from src.bearings_bank import (
    FOLDER,
    Bank,
    address_path,
    ask_path,
)
from src.data import ROOT
from src.edge_data import digest
from src.rays_data import VOLUMES, archive, source
from src.tangent_data import BOOKS, PREVIOUS

from .common import write


def inventory(books):
    paths = [
        PREVIOUS / "tmp" / "vocab.npy",
        PREVIOUS / "tmp" / "wild-q.npy",
        PREVIOUS / "tmp" / "minilm" / "model.safetensors",
    ]
    for b in books:
        paths.append(ask_path(b))
        paths.extend(address_path(b, key) for key in ("q", "k", "v", "hidden", "ids"))
        if b in BOOKS:
            paths.extend(
                [
                    PREVIOUS / "output" / f"{b}-exact.npz",
                    PREVIOUS / "tmp" / f"{b}-passages.json",
                    PREVIOUS / "data" / "questions.tsv",
                ]
            )
        else:
            paths.extend(
                [
                    archive(b, "means"),
                    source(b),
                    source(b).parent / f"scores-{b}.npz",
                    source(b).parent / f"pred-local-{b}.npz",
                ]
            )
    return [
        dict(name=str(p.relative_to(ROOT.parent)), bytes=p.stat().st_size, sha256=digest(p))
        for p in dict.fromkeys(paths)
    ]


def series(bank):
    def tick(name, h):
        if h % 4 == 3:
            print(bank.book, name, h + 1, round(time.perf_counter() - start, 3), flush=True)

    for mode in ("controls", "native", "centered", *TIED):
        start = time.perf_counter()
        if mode == "controls":
            order = bank.controls()
        elif mode in ("native", "centered"):
            order = bank.native(mode == "centered", tick)
        else:
            order = bank.tied(mode)
        yield mode, order, time.perf_counter() - start


def validate_order(order, n, m):
    if (
        order.shape != (n, 32)
        or order.dtype.kind not in "iu"
        or order.min() < 0
        or order.max() >= m
        or np.any(np.diff(np.sort(order, axis=1), axis=1) == 0)
    ):
        raise ValueError("Invalid source ordering")


def search(book, rows):
    bank = Bank.load(book)
    n, m = bank.where.shape()
    a, d = bank.where.ask[-1], bank.where.doc[-1]
    result = {}
    if m > 65536:
        raise ValueError("Two-byte source codes exhausted")
    for mode, order, seconds in series(bank):
        for key, x in order.items():
            validate_order(x, n, m)
            if key in result:
                raise ValueError("Duplicate scores")
            result[key] = x.astype(np.uint16)
        rows.append(
            dict(
                book=book,
                questions=n,
                passages=m,
                ask_tokens=a,
                doc_tokens=d,
                component=mode,
                lists=len(order),
                seconds=seconds,
                pairs=0
                if mode == "controls"
                else a * d * (12 if mode in ("native", "centered") else 1),
            )
        )
        print("done", book, mode, n, m, len(order), round(seconds, 3), flush=True)
    file = FOLDER / f"{book}-orders.npz"
    stage = file.with_suffix(".stage.npz")
    np.savez_compressed(stage, **result)
    stage.replace(file)


def main(split):
    if split not in ("dev", "test"):
        raise ValueError("Unknown panel")
    if split == "test" and not all(
        (ROOT / f).exists() for f in ("RAYS-READY.sha256", "BEARINGS-PICK.sha256")
    ):
        raise RuntimeError("Wait until both selections are sealed")
    books = BOOKS if split == "dev" else VOLUMES
    write("bearings_sources_" + split, inventory(books))
    rows = []
    for b in books:
        search(b, rows)
        write("bearings_work_" + split, rows)


if __name__ == "__main__":
    main(sys.argv[1])
