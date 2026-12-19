"""Reconstruct missing scores from a paid reply. All references remain closed."""

import sys

import numpy as np

from src.ash import MODES
from src.ash_score import compare
from src.data import CACHE, squad
from src.pine import MAIN
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals
from src.yew import METHODS, SPLITS, convert, ordered, price
from src.yew_record import available, reply

from .common import write

HOME = CACHE / "ash"
PRIMARY = METHODS.index((MAIN, 0.25))
MOMENTS = (
    "tv",
    "mass_error",
    "outside",
    "possible",
    "earlier",
    "same",
    "gained",
    "lost",
    "restored",
    "extended",
)


def population(stage):
    check(stage in (*SPLITS, "pilot"))
    split = "tune" if stage == "pilot" else stage
    data = squad(split)
    ix = ordered(split, data.ids, data.queries)
    return data, ix[:17] if stage == "pilot" else ix


def open_collection(stage):
    data, ix = population(stage)
    asks = [data.queries[j] for j in ix]
    return available(stage, data.docs, asks), data.docs


def modes(index):
    check(0 <= index < len(METHODS))
    return MODES if METHODS[index][1] < 1.0 else ("paid",)


def choose(prior, raw):
    """Treat all eight source calls as paid before ranking."""
    check(raw.shape == (*prior.shape, 7) and prior.ndim == 2 and prior.shape[1] == 8)
    check(np.isfinite(prior).all() and np.isfinite(raw).all())
    signal = raw[..., 2].astype(float) - 0.5 * raw[..., 3].astype(float)
    return (prior.astype(float) + 1.5 * signal).argmax(1)


def evaluate(state, docs, short, baseline, methods):
    work = state.work
    n, m = len(state.ids), len(methods)
    values = np.full((m, n * 8, 6), np.nan)
    diagnostic = np.full((m, n * 8, len(MOMENTS)), np.nan)
    for ix in work.chunks(128):
        offer, live = state.inputs(ix)
        pack = work.packet(ix)
        rows = compare(pack, ix, work, offer, live, short, baseline, methods)
        for k, (method, z, info) in enumerate(rows):
            check(methods[k] == method and set(info) == set(MOMENTS))
            values[k, ix] = z
            diagnostic[k, ix] = np.stack([info[name] for name in MOMENTS], axis=1)
    check(np.isfinite(diagnostic).all() and np.isfinite(values).all())
    raw = np.stack([convert(work, z, state.span, docs).reshape(n, 8, 7) for z in values])
    check(methods[0] == "paid" and np.array_equal(raw[0].reshape(n * 8, 7), short.raw))
    choice = np.stack([choose(state.prior["prior"], z) for z in raw])
    return dict(raw=raw, choice=choice, diagnostic=diagnostic.reshape(m, n, 8, -1).sum(2))


def file(stage, index):
    return HOME / f"{stage}_{index}.npz"


def store(path, arrays, verify):
    if verify or path.exists():
        with np.load(path) as old:
            check(
                set(old.files) == set(arrays)
                and all(np.array_equal(old[k], v) for k, v in arrays.items())
            )
    else:
        tmp = path.with_suffix(".temporary.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
    return dict(size=path.stat().st_size, sha256=digest(path))


def run(stage, verify):
    check(stage in (*SPLITS, "pilot"))
    check_seals("ASH-PLAN", "ASH-CORE", "ASH-READ-CODE", "YEW-CORE", "YEW-" + stage.upper())
    if stage != "pilot":
        check_seals("ASH-PILOT")
    if stage == "check":
        check_seals("ASH-CHOICE")
    HOME.mkdir(parents=True, exist_ok=True)
    state, docs = open_collection(stage)
    teacher = reply(stage, 0, state, docs)
    rows = []
    for j, (reader, rate) in enumerate(METHODS):
        short = teacher if j == 0 else reply(stage, j, state, docs)
        arrays = evaluate(state, docs, short, teacher, modes(j))
        row = dict(
            stage=stage,
            index=j,
            reader=reader,
            rate=rate,
            questions=len(state.ids),
            modes=len(modes(j)),
            **price(short.paid),
            **store(file(stage, j), arrays, verify),
        )
        rows.append(row)
        print(stage, j, reader, rate, row["modes"], row["size"], row["sha256"][:12], flush=True)
    name = "ash_" + stage + "_reads"
    if verify:
        from src.pine_data import receipt

        check(receipt(name) == [{k: str(v) for k, v in row.items()} for row in rows])
    else:
        write(name, rows)


if __name__ == "__main__":
    check(len(sys.argv) == 3 and sys.argv[2] in ("read", "verify"))
    run(sys.argv[1], sys.argv[2] == "verify")
