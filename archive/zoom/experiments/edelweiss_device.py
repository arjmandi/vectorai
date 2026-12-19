"""Independent exact-shape trial. Load no text, edit identifiers or labels here."""

import sys
from time import perf_counter as clock

import numpy as np

from src.clover import SIZES
from src.data import CACHE
from src.edelweiss_device import canonical, challenge, compare
from src.edelweiss_pad import Schedule, flatten, profile
from src.guten import check
from src.jonquil import DISPLAYS, PARTS, Inputs
from src.lavender import ADAPTERS
from src.myrtle_data import Panel
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .jonquil_read import raw_hash, read


def key(part, mode):
    check(part in PARTS and mode in ADAPTERS)
    return f"edelweiss_{part}_{mode}"


def reopen(part, mode, j):
    name = key(part, mode)
    check_seals(name.upper().replace("_", "-") + "-EXACT")
    (r,) = table(name + "_runs")
    path = CACHE / "edelweiss" / (name + ".npz")
    check(digest(path) == r["sha"])
    with np.load(path) as a:
        z = a["z"]
    check(raw_hash(z) == r["canonical"] == r["independent"])
    return z[j.lookup]


def execute(part, mode, act):
    import mlx.core as mx

    from .myrtle_train import load, seal

    name = key(part, mode)
    check(act in ("export", "verify"))
    seal()
    check_seals(
        "EDELWEISS-DEVICE-PLAN",
        "EDELWEISS-PAD-PLAN",
        "EDELWEISS-PAD-CODE",
        "EDELWEISS-PAD-CHECK",
        "EDELWEISS-DEVICE-CODE",
        "JONQUIL-READ-CODE",
        "MYRTLE-READ-CODE",
    )
    if act == "verify":
        check_seals(name.upper().replace("_", "-") + "-EXACT")
    j = Inputs.load(part)
    s = Schedule.reconstruct(Panel.load(part), j.extra)
    check(s.base == j.base)
    archived = read(part, mode, j)
    old = flatten(j.lookup, archived, len(s.width))
    model, row = load(mode)

    def evaluate(ids, mask):
        return np.asarray(model(mx.array(ids), mx.array(mask)))

    start = clock()
    first, a = canonical(s, old, evaluate)
    mid = clock()
    print("changed", part, mode, compare(old, first), round(mid - start, 3), flush=True)
    again, b = challenge(s, evaluate)
    stop = clock()
    summary = compare(first, again)
    print("replay", part, mode, summary, round(stop - mid, 3), flush=True)
    check(raw_hash(first) == raw_hash(again))
    shape = np.full(len(old), 16)
    groups = s.inputs()
    proof = profile(groups, first, s.minimum, shape)
    check(proof["changed"] == proof["mixed_shape"] == proof["flips"] == 0)
    check(all(len({first[j].tobytes() for j in g}) == 1 for g in groups))
    same = np.asarray([[i == k, left == right] for (i, left), (k, right) in zip(a, b, strict=True)])
    delta = first[j.lookup]
    changes = []
    for h, screen in enumerate(DISPLAYS):
        for t, w in enumerate(SIZES):
            changes.append(
                dict(
                    part=part,
                    mode=mode,
                    screen=screen,
                    width=w,
                    **compare(archived[:, h, t], delta[:, h, t]),
                )
            )
    for tag, idx in (("original", slice(None, s.base)), ("extra", slice(s.base, None))):
        changes.append(
            dict(
                part=part,
                mode=mode,
                screen=tag,
                width="distinct_calls",
                **compare(old[idx], first[idx]),
            )
        )
    path = CACHE / "edelweiss" / (name + ".npz")
    path.parent.mkdir(exist_ok=True)
    check(act == "export" or path.exists())
    sha = save(path, {"z": first})
    record = dict(
        part=part,
        mode=mode,
        weights=row["sha"],
        n=len(first),
        redo=int(s.redo.sum()),
        moved=int((~same[:, 0]).sum()),
        other_neighbours=int((~same[:, 1]).sum()),
        same_context=int(same.all(1).sum()),
        repeats=proof["duplicate_keys"],
        gaps=proof["changed"],
        original=raw_hash(old),
        canonical=raw_hash(first),
        independent=raw_hash(again),
        sha=sha,
        seconds1=mid - start,
        seconds2=stop - mid,
        peak=mx.get_peak_memory(),
    )
    if act == "export":
        write(name + "_runs", [record])
        write(name + "_moves", changes)
    (r,) = table(name + "_runs")
    check(
        all(str(v) == r[k] for k, v in record.items() if k not in ("seconds1", "seconds2", "peak"))
    )
    check(table(name + "_moves") == [{k: str(v) for k, v in t.items()} for t in changes])
    print(part, mode, act, record, flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
