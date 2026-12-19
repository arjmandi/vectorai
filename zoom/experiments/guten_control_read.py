"""Fresh reranking of independently chosen lists. Do not open the answer key here."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.guten import Shelf
from src.guten_controls import ARMS
from src.guten_joint import VARIANTS
from src.guten_rank import DIRECT, JOINT, fuse
from src.velocity_store import check_seals
from src.voice_encoder import digest as file_hash

from .guten_audit import OUT, save
from .guten_capture import METHODS, fingerprint, observe
from .guten_capture import load as reference
from .guten_control_inputs import LIST, PATH, digest, read_csv, stored
from .guten_data import catalog, inputs, require

FILES = OUT / "guten_controls_ranks.npz"
KINDS = ("initial", "prior_only", "all", "without_reader", "cheap", "modern", "whole", "cross")
NAMES = [arm + "__" + name for arm in ARMS for name in KINDS]
SEED = 802729


def valid(x, mode):
    n = 20 if mode == "whole" else 32
    require(all(x[k].shape == (30, n) and np.isfinite(x[k]).all() for k in (mode,)))
    key = "reader" if mode == "margin" else mode
    work = x[key + "_work"]
    require(work.shape == (30, n, 2) and (work > 0).all())


def check_record(x, log):
    require(set(x) == set(DIRECT) | {k + "_work" for k in VARIANTS})
    for k in VARIANTS:
        valid(x, "margin" if k == "reader" else k)
        cost = next(r for r in log if r["kind"] == k)
        charge = x[k + "_work"]
        require(cost["pairs"] == charge[:, :, 0].size)
        for j, field in enumerate(("tokens", "calls")):
            require(cost[field] == int(charge[:, :, j].sum()))
        require(cost["padded"] >= cost["tokens"] and cost["seconds"] > 0)


def arrays(plan, observations):
    """Only 'prior_only' deliberately holds the initial arm's neural observations fixed."""
    out = []
    solved = []
    main = {k: observations[0][k] for k in DIRECT}
    for i, x in enumerate(observations):
        rerank = fuse(
            plan["fusion"][i], plan["parent"][i], plan["full"][i], {k: x[k] for k in DIRECT}
        )
        fixed = fuse(plan["fusion"][i], plan["parent"][0], plan["full"][0], main)
        if i == 0:
            require(all(np.array_equal(fixed[k], rerank[k]) for k in JOINT))
        solved.append(rerank)
        options = dict(initial=plan["full"][i], prior_only=fixed["all"], **rerank)
        out.extend(options[name] for name in KINDS)
    result = np.stack(out, axis=1)
    require(result.shape == (30, len(NAMES), 20) and result.min() >= 0)
    require(result.max() < plan["fusion"].shape[2] <= np.iinfo("u2").max)
    require((np.diff(np.sort(result.astype("i4"), axis=2), axis=2) > 0).all())
    return result.astype("u2"), solved


def part(meta, key, seq, nets, ident):
    b = int(meta["book"])
    start = clock()
    book = inputs(meta)
    s = Shelf.build(book.chunks)
    z = stored(b, key)
    prep = clock() - start
    recorded = [None] * len(ARMS)
    times, stamps = [], []
    for pos, index in enumerate(seq):
        arm = ARMS[index]
        task = {k: a[index] for k, a in z.items()}
        file = PATH / f"neural_{b}_{arm}.npz"
        stamp = file.with_suffix(".json")
        if not stamp.exists():
            require(nets and not file.exists())
            x, bill = observe(book, s, task, nets)
            keep = {k: x[k] for k in (*DIRECT, *(k + "_work" for k in VARIANTS))}
            check_record(keep, bill)
            temp = file.with_suffix(".building")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **keep)
            record = dict(
                book=b,
                method=arm,
                slot=pos,
                source=meta["input"],
                weights=ident,
                list=key,
                hash=file_hash(temp),
                bill=bill,
                prep=prep,
            )
            temp.replace(file)
            stamp.write_text(json.dumps(record) + "\n")
        receipt = json.loads(stamp.read_bytes())
        require(receipt["book"] == b and receipt["method"] == arm and receipt["slot"] == pos)
        require(
            receipt["weights"] == ident
            and receipt["list"] == key
            and receipt["source"] == meta["input"]
        )
        require(receipt["hash"] == file_hash(file))
        with np.load(file, allow_pickle=False) as read:
            values = dict(read)
        check_record(values, receipt["bill"])
        times.extend(dict(book=b, arm=arm, slot=pos, **r) for r in receipt["bill"])
        stamps.append(
            dict(
                book=b,
                arm=arm,
                slot=pos,
                source=meta["input"],
                frozen=key,
                models=ident,
                observations=digest(values),
                prep=receipt["prep"],
            )
        )
        recorded[index] = values
    rank, full = arrays(z, recorded)
    # Checking archived primary measurements cannot determine any competing arm's ranking.
    _, previous = reference(meta, ident)
    check = []
    for k in DIRECT:
        old = previous["reply_" + k]
        fresh = recorded[0][k]
        check.append(
            dict(
                book=b,
                component=k,
                n=old.size,
                different=int((old != fresh).sum()),
                maximum=float(np.max(np.abs(fresh - old))),
            )
        )
    for k in VARIANTS:
        require(np.array_equal(previous[k + "_work"], recorded[0][k + "_work"]))
    for k in JOINT:
        require(
            np.array_equal(previous["ranks"][:, METHODS.index(k)], full[0][k]),
            "Primary rank changed " + k,
        )
    return rank, times, stamps, check


def run(mode):
    require(mode in ("export", "verify", "pilot"))
    check_seals(
        "GUTEN-CONTROLS-PLAN",
        "GUTEN-CONTROLS-CORE",
        "GUTEN-CONTROLS-SEARCH",
        "GUTEN-CONTROLS-INPUTS",
        "GUTEN-OBSERVATIONS",
        "GUTEN-CAPTURE",
        "GUTEN-RANKER",
        "GUTEN-JOINT",
    )
    ident = fingerprint(dict.fromkeys(VARIANTS.values()))
    require(ident == read_csv("guten_device")[0]["models"])
    nets = None
    if mode != "verify":
        import mlx.core as mx

        from src.net import Net

        nets = {k: Net(k, mx.float16) for k in dict.fromkeys(VARIANTS.values())}
        mx.synchronize()
    rng = np.random.default_rng(SEED)
    parts, times, logs, audit, order = [], [], [], [], []
    for i, (meta, frozen) in enumerate(zip(catalog(), read_csv(LIST), strict=True)):
        start = clock()
        b = int(meta["book"])
        require(b == int(frozen["book"]))
        seq = rng.permutation(len(ARMS)).tolist()
        x, bill, captured, repeat = part(meta, frozen["assigned"], seq, nets, ident)
        times.extend(bill)
        logs.extend(captured)
        parts.append(x)
        audit.extend(repeat)
        order.append(b)
        print(
            mode,
            i + 1,
            b,
            len(bill),
            round(clock() - start, 3),
            sum(v["different"] for v in repeat),
            flush=True,
        )
        if mode == "pilot":
            return
    require(len(parts) == 100)
    z = dict(order=np.array(order, "i4"), names=np.array(NAMES), ranks=np.stack(parts))
    if mode == "export" and not FILES.exists():
        with FILES.open("xb") as f:
            np.savez_compressed(f, **z)
    with np.load(FILES, allow_pickle=False) as r:
        require(set(r.files) == set(z) and all(np.array_equal(z[k], r[k]) for k in z))
    for k, table in (("cost", times), ("measurements", logs), ("repeat", audit)):
        save("guten_controls_" + k, table, mode)


if __name__ == "__main__":
    run(sys.argv[1])
