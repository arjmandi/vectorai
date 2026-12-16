"""Sealed private trajectories with importable numeric inventory, independent of MLX."""

import json
from pathlib import Path

import numpy as np

from .folio_data import BASE, ROOT, digest, pack
from .folio_handles import commit

HOME = BASE / "velocity"
FIELDS = ("state", "small", "final")


def check_seals(*names):
    for stem in names:
        rows = (ROOT / (stem + ".sha256")).read_text().splitlines()
        if not rows:
            raise ValueError(f"No sources in {stem}")
        for line in rows:
            h, path = line.split("  ", 1)
            if digest((ROOT / path).read_bytes()) != h:
                raise ArithmeticError(f"Stale {path}")


def paths(ref, short, location=HOME):
    if ref.split != "train" or (short and ref.article != 0):
        raise ValueError("Training observations only")
    label = "warm" if short else f"train-{ref.article:03d}"
    folder = Path(location)
    return folder / (label + ".npz"), folder / (label + ".json")


def identify(ref, short, book, tails):
    return dict(
        article=ref.article,
        split=ref.split,
        short=int(short),
        prefix=len(book.prefix),
        n=len(tails),
        ask=sum(map(len, tails)),
        document=commit(book.prefix),
        suffix=commit(tails),
    )


def save(ref, short, info, values, location=HOME):
    dest, meta = paths(ref, short, location)
    if meta.exists() or set(values) != set(FIELDS):
        raise ValueError("Existing or incomplete publication")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.with_suffix(".tmp")
    with stage.open("wb") as file:
        np.savez(file, **values)
    receipt = dict(info, bytes=stage.stat().st_size, sha256=digest(stage.read_bytes()))
    stage.replace(dest)
    tmp = meta.with_suffix(".part")
    tmp.write_bytes(pack(receipt))
    tmp.replace(meta)
    return receipt


def read(ref, short=False, location=HOME):
    dest, meta = paths(ref, short, location)
    info = json.loads(meta.read_bytes())
    if not (
        info["article"] == ref.article
        and info["split"] == "train"
        and info["short"] == int(short)
        and info["bytes"] == dest.stat().st_size
        and digest(dest.read_bytes()) == info["sha256"]
    ):
        raise ArithmeticError("Wrong trajectory")
    with np.load(dest, allow_pickle=False) as src:
        data = {k: src[k] for k in FIELDS}
    return info, data
