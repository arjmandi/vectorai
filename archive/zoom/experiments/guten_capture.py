"""Compute and seal the ungraded rankings and separate receipts of the neural work."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, OUT, RESULTS
from src.guten import Shelf
from src.guten_joint import VARIANTS, evaluate
from src.guten_rank import BASE, CANDIDATES, DIRECT, JOINT, TOP, fuse, pack, rank
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import ROOT, catalog, inputs, require
from .guten_encode import load as vectors
from .guten_field import load as locations

METHODS = BASE + JOINT
OUTPUT = OUT / "guten_ranks.npz"


def paths(idx):
    base = ROOT / f"{int(idx)}-capture"
    return base.with_suffix(".npz"), base.with_suffix(".json")


def verify_ranks(z, n, requests=30):
    require(z.dtype.kind in "iu" and z.shape == (requests, len(METHODS), TOP))
    require((z >= 0).all() and (z < n).all() and (np.diff(np.sort(z, axis=-1), axis=-1) > 0).all())


def check_coords(x):
    shape = x["parent"].shape
    require(shape[1] == CANDIDATES and x["full"].shape == (shape[0], TOP))
    for k in DIRECT:
        expected = x["full"].shape if k == "whole" else shape
        require(x["reply_" + k].shape == expected)
    require(x["coords"].shape == (*shape, 8) and x["other"].shape == (*shape, 28))
    a, b, u, v = np.moveaxis(x["coords"][..., :4], 2, 0)
    require(np.all((x["lo"] <= a) & (a < b) & (b <= x["hi"]) & (u >= 0) & (u < v)))
    require(np.all((x["left"] <= x["peak"]) & (x["peak"] < x["right"])))
    p = x["starts"][..., 2]
    require((p >= 0).all() and (p.sum(2) <= 1.00001).all() and (p.sum(2) > 0).all())
    require(all(np.isfinite(v).all() for v in x.values()))
    require(
        np.allclose(
            x["reply_margin"],
            x["other"][..., 0] + x["other"][..., 1] - x["other"][..., 2],
            atol=2e-5,
        )
    )


def complete(plan, raw):
    responses = {k: raw[k] for k in DIRECT}
    masks = fuse(plan["fusion"], plan["parent"], plan["full"], responses)
    return masks


def load(meta, identity=None):
    f, path = paths(meta["book"])
    stamp = json.loads(path.read_bytes())
    row = stamp["book"]
    require(row["book"] == meta["book"] and row["split"] == meta["split"])
    require(row["input"] == meta["input"] and digest(f) == row["sha"])
    require(identity is None or row["models"] == identity)
    with np.load(f) as z:
        raw = {k: z[k] for k in z.files}
    verify_ranks(raw["ranks"], int(meta["passages"]), int(meta["questions"]))
    check_coords(raw)
    masks = complete(raw, {k: raw["reply_" + k] for k in DIRECT})
    for k, v in masks.items():
        require(np.array_equal(raw["ranks"][:, METHODS.index(k)], v))
    require([r["kind"] for r in stamp["times"]] == list(VARIANTS))
    for t in stamp["times"]:
        v = raw[t["kind"] + "_work"]
        require((v > 0).all() and v.shape[-1] == 2 and v[..., 0].size == t["pairs"])
        require(
            t["tokens"] == int(v[..., 0].sum()) <= t["padded"]
            and int(v[..., 1].sum()) == t["calls"]
        )
    return stamp, raw


def prepare(meta, trial=False):
    book = inputs(meta)
    receipt, bank = vectors(meta)
    packet, geo = locations(meta)
    if trial:
        book.questions = book.questions[:2]
        bank["question"] = bank["question"][:2]
        geo = {k: a[:2] for k, a in geo.items()}
    t = clock()
    shelf = Shelf.build(book.chunks)
    u = clock()
    scores = rank(shelf, geo, bank)
    labels = scores.labels()
    v = clock()
    plan = pack(scores, shelf, geo)
    trace = dict(
        vector=receipt["sha"],
        field=packet["book"]["sha"],
        layout=u - t,
        search=v - u,
        retain=clock() - v,
    )
    return book, shelf, plan, trace, labels


def observe(book, shelf, plan, nets, trial=False):
    joint = {}
    times = []
    for k, model in VARIANTS.items():
        addr = plan["full" if k == "whole" else "ids"]
        if trial:
            addr = addr[:, :3]
        y, stats = evaluate(nets[model], shelf, book.questions, addr, k)
        require(not (set(y) & set(joint)))
        times.append(dict(kind=k, **stats))
        joint.update(y)
    return joint, times


def fingerprint(names):
    hashes = {}
    for k in names:
        path = CACHE / k
        files = [
            "config.json",
            "model.safetensors",
            "vocab.txt" if k == "reader" else "tokenizer.json",
        ]
        if k == "ettin":
            files.extend(w + "/model.safetensors" for w in ("2_Dense", "3_LayerNorm", "4_Dense"))
        hashes[k] = {p: digest(path / p) for p in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def trial(nets, device):
    meta = catalog()[0]
    book, shelf, plan, _, masks = prepare(meta, True)
    base = np.array([list(r) for r in plan["full"]])
    require(np.array_equal(base, masks["fusion"]))
    out, times = observe(book, shelf, plan, nets, True)
    for k, v in out.items():
        require(np.isfinite(v).all(), k)
    for t in times:
        print(device, t)
    require(out["coords"].shape == (2, 3, 8))
    for i, j in np.ndindex(2, 3):
        a, b, u, v = out["coords"][i, j, :4]
        key = plan["parent"][i, j]
        require(shelf.begin[a] <= u < v <= shelf.end[b - 1] and shelf.chunks[key][u:v].strip())
    print(device, "valid", int(sum(x["calls"] for x in times)))


def main(mode):
    import mlx.core as mx

    require(mode in ("cpu", "pilot", "serve"))
    if mode == "cpu":
        mx.set_default_device(mx.cpu)
    from src.net import Net

    check_seals(
        "GUTEN-PLAN",
        "GUTEN-DATA",
        "GUTEN-READ",
        "GUTEN-ENCODER",
        "GUTEN-GEOMETRY",
        "GUTEN-FIELD",
        "GUTEN-CLOCK",
        "GUTEN-PEAKS",
        "GUTEN-RANK-PLAN",
        "GUTEN-RANKER",
        "GUTEN-JOINT",
        "GUTEN-CAPTURE",
    )
    if mode != "cpu":
        check_seals("GUTEN-BGE")
    t0 = clock()
    dtype = mx.float32 if mode == "cpu" else mx.float16
    nets = {k: Net(k, dtype) for k in dict.fromkeys(VARIANTS.values())}
    setup = clock() - t0
    ident = fingerprint(nets)
    print(mode, ident, round(setup, 3), flush=True)
    if mode != "serve":
        trial(nets, mode)
        return
    require(not OUTPUT.exists() and not (RESULTS / "guten_capture.csv").exists())
    logs, stats, ranks = [], [], []
    vec_records = catalog(name="guten_bge")
    term_records = catalog(name="guten_field")
    for meta, vr, fr in zip(catalog(), vec_records, term_records, strict=True):
        i = meta["book"]
        f, dest = paths(i)
        if not dest.exists():
            t = clock()
            book, shelf, plan, trace, base = prepare(meta)
            raw, times = observe(book, shelf, plan, nets)
            v = clock()
            methods = base | complete(plan, raw)
            r = np.stack([methods[k] for k in METHODS], axis=1).astype("i4")
            verify_ranks(r, len(shelf.chunks))
            clean = {"reply_" + k if k in DIRECT else k: y for k, y in raw.items()}
            require(not (set(clean) & set(plan)))
            check_coords(plan | clean)
            info = dict(
                book=i,
                split=meta["split"],
                input=meta["input"],
                models=ident,
                **trace,
                post=clock() - v,
                whole=clock() - t,
            )
            np.savez(f, ranks=r, **plan, **clean)
            info.update(sha=digest(f), bytes=f.stat().st_size)
            dest.write_text(json.dumps(dict(book=info, times=times)) + "\n")
            del raw, clean, shelf, book, plan
        stamp, data = load(meta, ident)
        info = stamp["book"]
        require(info["vector"] == vr["sha"] and info["field"] == fr["sha"])
        logs.append(info)
        stats.extend(dict(book=i, partition=meta["split"], **x) for x in stamp["times"])
        ranks.append(data["ranks"])
        print(
            info["split"], i, len(logs), round(info["whole"], 3), round(clock() - t0, 2), flush=True
        )
    require(len(logs) == 100)
    np.savez_compressed(
        OUTPUT,
        order=np.array([int(r["book"]) for r in logs], "i4"),
        methods=np.asarray(METHODS),
        ranks=np.stack(ranks),
    )
    write("guten_capture", logs)
    write("guten_joint", stats)
    write(
        "guten_device",
        [
            dict(
                models=ident,
                seconds=setup,
                books=len(logs),
                rank_hash=digest(OUTPUT),
                bytes=OUTPUT.stat().st_size,
            )
        ],
    )


if __name__ == "__main__":
    require(len(sys.argv) == 2)
    main(sys.argv[1])
