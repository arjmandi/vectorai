"""New requests to the variable-attention chapter records, with a separate reference."""

import sys
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.native import extension
from src.orient import RANK, normalize, stop
from src.orient_compare import MODELS, SAMPLES, audit, grid, raw_scores
from src.portrait import ensure
from src.velocity_store import check_seals
from src.voice_encoder import Encoder, digest

from .common import write
from .emphasis_write import store_csv
from .orient_build import HOME, KINDS, load, manifest, pack, unpack
from .reader_replay import records
from .voice_encode import MODEL, inventory

POINTS = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0)
TIMED = ("raw", "adaptive", "fixed", "uniform", "learned", *SAMPLES)
REPEATS = 5


def request(split, bid, j, k):
    fingerprint = sha256(f"orient-1/{split}/{bid}/{j}/{k}".encode()).digest()
    return int.from_bytes(fingerprint[:7], "little") / 2**54


def rank(y, owner):
    actual = y[np.arange(len(y)), owner]
    ahead = np.sum(y > actual[:, None], axis=1)
    ties = np.sum(y == actual[:, None], axis=1)
    ensure((ties >= 1).all() and np.isfinite(y).all())
    rank1 = (ahead == 0) / ties
    h = np.r_[0, np.cumsum(1 / np.arange(1, y.shape[1] + 1))]
    rr = (h[ahead + ties] - h[ahead]) / ties
    return rank1, rr, actual


def address(y):
    return y.argmax(1)


def labels(split, bid, chapters, encoder, pilot):
    from .story_data import targets

    accounts = targets(split, bid)["chapters"]
    ensure(len(accounts) == len(chapters) and all(accounts))
    ix = [(j, k) for j, d in enumerate(accounts) for k in range(len(d))]
    t = np.array([request(split, bid, j, k) for j, k in ix])
    a = clock()
    data, stats = encoder([s for group in accounts for s in group])
    z = normalize(data)
    dt = clock() - a
    ensure(len(z) == len(t))
    tag = ""
    if not pilot:
        path = HOME / f"{split}-{bid}-questions.npz"
        np.savez(path, index=np.array(ix, dtype="i"), time=t, vectors=data)
        tag = digest(path)
    return ix, t, z, dict(split=split, book=bid, requests=len(ix), **stats, seconds=dt, sha=tag)


def profile(chapters, z, owner):
    rows = []
    for t in POINTS:
        y = z @ np.vstack([c.full([t]) for c in chapters]).T
        top, rr, score = rank(y, owner)
        rows.append((top, rr, score, address(y)))
    return np.stack(rows, axis=2)


def call(k, arrays, chapters, t, z, engine):
    if k == "raw":
        return raw_scores(chapters, t, z)
    if k in ("uniform", "learned"):
        return z @ arrays[k].T
    if k in ("adaptive", "fixed"):
        return engine.adaptive(t, z, arrays["adaptive"], k == "adaptive")
    ensure(k in SAMPLES)
    return getattr(engine, k)(t, z, arrays[k])


def timings(split, bid, arrays, chapters, t, z, truth, checks, rounds=REPEATS):
    rows = []
    engine = extension("orient")
    rng = np.random.default_rng([9083, int(bid)])
    for k in TIMED:
        call(k, arrays, chapters, t, z, engine)
    for i in range(rounds):
        for slot, j in enumerate(rng.permutation(len(TIMED))):
            k = TIMED[j]
            start = clock()
            out = call(k, arrays, chapters, t, z, engine)
            elapsed = clock() - start
            if k in ("adaptive", "fixed"):
                ensure(
                    np.array_equal(out[0], checks[k]["active"])
                    and np.array_equal(out[1][:, 0], checks[k]["bill"])
                )
            elif k == "raw":
                ensure(np.max(abs(out - truth)) < 1e-10)
            else:
                value = out[1] if k in SAMPLES else out
                ensure(np.max(abs(value - checks[k]["scores"])) < 1e-8)
            rows.append(
                dict(
                    split=split,
                    book=bid,
                    round=i,
                    slot=slot,
                    method=k,
                    n=len(t),
                    chapters=len(chapters),
                    seconds=elapsed,
                )
            )
    return rows


def detail(split, bid, chapters, ix, t, z, arrays, pilot=False):
    own = np.array([v[0] for v in ix])
    truth = raw_scores(chapters, t, z)
    direct, rr, correct = rank(truth, own)
    target = address(truth)
    panels = profile(chapters, z, own)
    size = np.array([len(c.u) for c in chapters])
    check = {}
    rows = []
    views = []
    ages = []
    for i, (j, k) in enumerate(ix):
        ensure(0 <= t[i] <= 4)
        for f, setting in enumerate(POINTS):
            v = panels[:, i, f]
            views.append(
                dict(
                    split=split,
                    book=bid,
                    chapter=j + 1,
                    reference=k + 1,
                    setting=setting,
                    top=v[0],
                    rr=v[1],
                    cosine=v[2],
                    address=int(v[3]) + 1,
                )
            )
    for kind in MODELS:
        tab = arrays["adaptive" if kind == "fixed" else kind]
        info = audit(tab, t, z, truth, kind)
        check[kind] = info
        masked = np.where(info["active"], info["scores"], -np.inf)
        chosen = address(masked)
        best = masked.max(1, keepdims=True)
        amount = (masked == best).sum(1)
        top = (masked[np.arange(len(own)), own] == best[:, 0]) / amount
        need = np.where(info["certified"], 0, info["active"] @ size)
        for i, (j, k) in enumerate(ix):
            rows.append(
                dict(
                    split=split,
                    book=bid,
                    chapter=j + 1,
                    reference=k + 1,
                    setting=t[i],
                    n=len(chapters),
                    method=kind,
                    answer=target[i] + 1,
                    choice=chosen[i] + 1,
                    agreement=int(target[i] == chosen[i]),
                    full=direct[i],
                    full_rr=rr[i],
                    cosine=correct[i],
                    top=top[i],
                    remaining=info["possible"][i],
                    extra=need[i],
                    depth=info["depth"][i],
                    reads=info["bill"][i],
                    certified=int(info["certified"][i]),
                    false=int(info["false"][i]),
                    error=info["worst"][i],
                    width=info["width"][i],
                    excess=info["excess"][i],
                    native=info["noise"][i],
                )
            )
    center, lo, hi = grid(arrays["adaptive"], t, z, "adaptive")
    for d in range(1, RANK + 1):
        pool, cost, _, resolved = stop(lo[:, :, :d], hi[:, :, :d])
        proposed = np.where(pool, center[:, :, d - 1], -np.inf)
        fixed = address(proposed)
        ensure(not np.any(resolved & (fixed != target)))
        for i, (j, k) in enumerate(ix):
            ages.append(
                dict(
                    split=split,
                    book=bid,
                    chapter=j + 1,
                    reference=k + 1,
                    n=len(chapters),
                    depth=d,
                    certified=int(resolved[i]),
                    same=int(fixed[i] == target[i]),
                    remaining=int(pool[i].sum()),
                    active_reads=int(cost[i]),
                    fixed_reads=d * len(chapters),
                )
            )
    times = timings(split, bid, arrays, chapters, t, z, truth, check, 1 if pilot else REPEATS)
    return rows, views, ages, times


def main(split):
    check_seals("ORIENT-PLAN", "ORIENT-EQUATION", "ORIENT-BUILD", "ORIENT-READER", "VOICE-ENCODER")
    pilot = split == "pilot"
    if pilot:
        from .voice_fit import restore, setup

        pair = setup(), restore(HOME.parent / "voice" / "pilot.npz")
        split = "train"
        books = [(bid, None, None) for bid in ("20", "1404")]
    else:
        check_seals(
            "ORIENT-" + split.upper() + "-RECORDS",
            "VOICE-" + split.upper() + "-POSITIONS",
            "VOICE-ARRAYS",
        )
        books = manifest(split)
        pair = None
        bank = {(v["book"], v["kind"]): v for v in records("orient_" + split + "_records")}
    start = clock()
    encoder = Encoder(MODEL)
    if not pilot:
        ensure({v["model"] for v in records("voice_weights")} == {inventory(encoder.files)})
    extension("orient")
    init = clock() - start
    results = []
    series = []
    fees = []
    steps = []
    logs = []
    for bid, meta, info in books:
        chapters = load(split, bid, pair, meta, info)
        arrays = {k: pack(chapters, k) if pilot else unpack(bank[bid, k]) for k in KINDS}
        ix, t, z, note = labels(split, bid, chapters, encoder, pilot)
        rows, views, ages, stamps = detail(split, bid, chapters, ix, t, z, arrays, pilot)
        results.extend(rows)
        series.extend(views)
        steps.extend(ages)
        logs.append(dict(**note, setup=init if not logs else 0))
        fees.extend(stamps)
        cuts = sum(r["certified"] for r in rows if r["method"] == "adaptive")
        print(split, bid, len(logs), len(t), cuts, len(rows), round(clock() - start, 3), flush=True)
    if pilot:
        return
    prefix = "orient_" + split + "_"
    ensure(len(results) == (1312 if split == "val" else 949) * len(MODELS))
    for name, data in (("answers", results), ("profiles", series), ("prefix", steps)):
        store_csv(RESULTS / (prefix + name + ".csv.gz"), data)
    write(prefix + "questions", logs)
    write(prefix + "times", fees)
    print("verified", split, len(results), len(series), len(steps), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"], ["pilot"]))
    main(sys.argv[1])
