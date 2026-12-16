"""Local-only call and trajectory archives. Public receipts contain no logits or state."""

import json
from pathlib import Path

import numpy as np

from .folio_data import BASE, digest, pack
from .velocity_fit import Path as Trajectory

HOME = BASE / "runs" / "horizon"


def label(pair, short=False):
    if pair.split == "train" and pair.article == 0:
        return "interface" if short else "trial"
    if pair.split != "dev" or not 0 <= pair.article < 86 or short:
        raise ValueError("Invalid train or evaluation identifier")
    return f"{pair.article:03d}"


def paths(pair, short=False, home=HOME):
    stem = Path(home) / label(pair, short)
    return tuple(stem.with_suffix(ext) for ext in (".json", ".npz", ".receipt"))


def match(pair, x, short):
    if (
        x["article"] != pair.article
        or x["split"] != pair.split
        or x["short"] != short
        or not x["n"]
        or not x["prefix"]
        or x["ask"] < x["n"]
    ):
        raise ValueError("Incorrect archive identity")


def receipt(x, raw, states):
    report = {k: v for k, v in x.items() if not isinstance(v, (dict, list, tuple))}
    return dict(
        report,
        sha256=digest(raw),
        trajectory=digest(states),
        archive_bytes=len(raw),
        state_bytes=len(states),
    )


def save(pair, x, arrays, home=HOME):
    match(pair, x, x["short"])
    dest, data, stamp = paths(pair, x["short"], home)
    if stamp.exists() or set(arrays) != {"state", "small", "final"}:
        raise ValueError("Existing or incomplete run")
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = pack(x)
    block = data.with_suffix(".tmp")
    with block.open("wb") as file:
        np.savez(file, **arrays)
    rec = receipt(x, raw, block.read_bytes())
    block.replace(data)
    for path, b in ((dest, raw), (stamp, pack(rec))):
        temp = path.with_suffix(".tmp")
        temp.write_bytes(b)
        temp.replace(path)
    return rec


def read(pair, short=False, home=HOME):
    dest, data, stamp = paths(pair, short, home)
    raw = dest.read_bytes()
    item = json.loads(raw)
    match(pair, item, short)
    check = json.loads(stamp.read_bytes())
    if receipt(item, raw, data.read_bytes()) != check:
        raise ArithmeticError("Modified trajectory, call or receipt")
    with np.load(data, allow_pickle=False) as buf:
        if set(buf.files) != {"state", "small", "final"}:
            raise ValueError("Unexpected trajectory entries")
        values = {k: buf[k] for k in buf.files}
    return item, values, check


def observed(x, arrays, tails):
    if len(tails) != x["n"] or sum(map(len, tails)) != x["ask"]:
        raise ValueError("Unexpected request lengths")
    return Trajectory(
        x["article"], x["prefix"], np.array(list(map(len, tails)), np.int64), **arrays
    )
