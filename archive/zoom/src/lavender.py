"""Independent per-view feature streams. No other edit enters a representation."""

import hashlib

import numpy as np

from .clover_features import blocks, designs
from .clover_fit import infer
from .clover_store import fitted, load, records
from .clover_store import reopen as old
from .data import CACHE
from .guten import check
from .myrtle import choice
from .myrtle_data import HOME as EARLIER
from .myrtle_data import Panel
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "lavender"
ADAPTERS = ("ordinary", "joint")
KEYS = ("ordinary", "joint", "letter", "ridge_avg", "graph_avg", "boost_avg")


def logits(mode, part):
    check(mode in ADAPTERS and part in ("dev", "test"))
    f = EARLIER / (mode + "_" + part + ".npz")
    check_seals("MYRTLE-" + mode.upper() + "-TRAINED")
    fit = max(table("myrtle_" + mode), key=choice)
    if part == "test":
        check_seals("MYRTLE-" + mode.upper() + "-VIEWS")
        (r,) = table("myrtle_" + mode + "_views")
        check(digest(f) == r["sha"] and r["weights"] == fit["sha"] and r["epoch"] == fit["epoch"])
        expected = r["raw"]
    else:
        expected = fit["scores"]
    with np.load(f) as z:
        a = z["logits"]
    check(hashlib.sha256(a.tobytes()).hexdigest() == expected and np.isfinite(a).all())
    return a


def reconstruct(part):
    check_seals(
        "CLOVER-DAISY-FIT",
        "CLOVER-DAISY-" + part.upper() + "-VOTES",
        "CLOVER-FIT-CODE",
        "MYRTLE-INPUTS",
        "MYRTLE-INPUT-CODE",
        "DAISY-" + part.upper() + "-READ",
    )
    signals = load("daisy", part)
    labels, previous = old("daisy", part)
    lookup = signals.lookup
    panel = Panel.load(part)
    from .daisy_read import inventory

    pack, _ = inventory(part)
    check(np.array_equal(lookup, pack["lookup"]))
    check(np.array_equal(pack["order"][lookup], panel.lookup))
    current = signals.values[:, -1][lookup]
    positions = {p.name: i for i, p in enumerate(labels)}
    check(
        len(labels) == len(positions)
        and np.array_equal(previous[:, :, positions["letter"]], current.argmax(2))
    )
    tags = ["letter", *ADAPTERS]
    streams = [current, *[logits(k, part) for k in ADAPTERS]]
    n = len(lookup)
    for j, (d, r) in enumerate(zip(designs("daisy"), records("daisy_fit"), strict=True)):
        f = fitted("daisy", j)
        check(digest(f) == r["sha"])
        with np.load(f) as z:
            score = infer(blocks(signals, d), dict(z), d).reshape(n, 4, -1, 3)
        check(len(tuple(d.policies())) == score.shape[2])
        for h, p in enumerate(d.policies()):
            y = score[:, :, h]
            check(labels[positions[p.name]] == p)
            check(np.array_equal(previous[:, :, positions[p.name]], y.argmax(2)))
            streams.append(y)
            tags.append(p.name)
    cube = np.stack(streams, axis=2).astype("d")
    check(cube.shape == (n, 4, 67, 3) and np.isfinite(cube).all())
    check((np.abs(np.diff(cube, axis=1)[np.diff(lookup, axis=1) == 0]) < 1e-10).all())
    return dict(words=signals.words, score=cube, tags=np.array(tags))


def path(part):
    return HOME / (part + "-scores.npz")


def reopen(part):
    check_seals("LAVENDER-" + part.upper() + "-SCORES")
    (r,) = table("lavender_" + part + "_scores")
    check(digest(path(part)) == r["sha"])
    with np.load(path(part)) as z:
        return dict(z)


def centered(x):
    return x - x.mean(-1, keepdims=True)


def compress(raw):
    x = raw["score"]
    tags = list(raw["tags"])

    def avg(prefix, piece):
        ix = [i for i, t in enumerate(tags) if t.startswith(prefix) and piece in t]
        check(len(ix) > 0)
        return x[:, :, ix].mean(2)

    items = [x[:, :, tags.index(t)] for t in KEYS[:3]]
    items += [
        x[
            :,
            :,
            [
                i
                for i, t in enumerate(tags)
                if t.startswith("ridge_") and t.split("_")[-2] == str(k)
            ],
        ].mean(2)
        for k in (0, 4)
    ]
    items.append(avg("boost_", "letter"))
    y = centered(np.stack(items, axis=2))
    check(y.shape == (*x.shape[:2], len(KEYS), 3))
    return y


def histories(z, words):
    """Visit only the current prefix. Repeating an unchanged view must leave the state fixed."""
    check(z.shape[:2] == words.shape and z.ndim == 4 and (np.diff(words, axis=1) >= 0).all())
    seen = z[:, 0].copy()
    first = seen.copy()
    prior = seen.copy()
    k = np.zeros(len(z), int)
    records = []
    for j in range(z.shape[1]):
        active = words[:, j] > (0 if j == 0 else words[:, j - 1])
        if j == 0:
            check(not active.any())
        fresh = active & (k == 0)
        first[fresh] = z[fresh, j]
        prior[active] = seen[active]
        seen[active] = z[active, j]
        k += active
        records.append(np.concatenate([seen, z[:, 0], first, prior], axis=1))
    return np.stack(records, axis=1)
