"""Frozen document decisions. Repeat every padded batch before opening the test labels."""

import json
import sys
import time

import numpy as np

from src.scope_pair import ROOT, check, lock, save, sha, stamp
from src.xp_data import HOME, PARTS, emit, read, write_local
from src.xp_model import LEVELS, Apple, groups, verified

from .xp_check import PINS
from .xp_tokens import lines

N = 24
RUN = HOME / "responses"


def accept(level, live=True):
    check(level in LEVELS)
    lock(*PINS, "XPROVENCE-REFERENCE", "XPROVENCE-NUMERICS", "XPROVENCE-READ-CODE")
    rows = read(level)
    check(len(rows) == 17 and all(int(r["pass_all"]) == 1 for r in rows))
    if live:
        lock("XPROVENCE-CHOICE")
        check((ROOT / "XPROVENCE-LEVEL").read_text().strip() == level)
    verified()


def summarize(out):
    check(out["token"].shape[-1] == 2 and all(np.isfinite(v).all() for v in out.values()))
    return dict(blocks=len(out["ix"]), tokens=len(out["token"]), digest=stamp(out))


def collect(net, batches):
    ix, ranks, words = [], [], []
    time_model, padded = 0.0, 0
    start = time.perf_counter()
    for pos, x, mask in batches:
        t = time.perf_counter()
        score, token = net(x, mask)
        # Force completion before accumulating the cost of the next batch.
        token = np.array(token, copy=True)
        score = np.array(score, copy=True)
        time_model += time.perf_counter() - t
        check(score.shape == (len(pos),) and token.shape == (*x.shape, 2))
        ix.append(pos)
        ranks.append(score)
        words.append(token[mask])
        padded += mask.size
    out = dict(ix=np.concatenate(ix), rank=np.concatenate(ranks), token=np.concatenate(words))
    elapsed = time.perf_counter() - start
    return out, dict(batches=len(batches), padded=padded, model_s=time_model, gather_s=elapsed)


def batches(a):
    pending = []
    for group in groups(a):
        pending.append(group)
        if len(pending) == N:
            yield pending
            pending = []
    if pending:
        yield pending


def speed(net, a, level, tag):
    probe = list(groups(a))
    idx = np.unique(np.rint(np.linspace(0, len(probe) - 1, min(len(probe), 16))).astype(int))
    run = [probe[k] for k in idx]
    _, first = collect(net, run[:1])
    out, price = collect(net, run)
    return dict(
        level=level,
        part=tag,
        rows=len(a.doc),
        tokens=len(a.ids),
        batches=len(probe),
        padded=sum(m.size for _, _, m in probe),
        sample_batches=len(run),
        sample_tokens=len(out["token"]),
        sample_padded=price["padded"],
        sample_seconds=price["gather_s"],
        warm_s=first["gather_s"],
        projection_s=price["gather_s"] * len(probe) / len(run),
        output=stamp(out),
    )


def base(level, part, j):
    check(part in PARTS and level in LEVELS and j >= 0)
    return RUN / f"{level}_{part}_{j:04d}"


def reopen(level, part, tag):
    p = base(level, part, int(tag["shard"])).with_suffix(".npz")
    check(tag["sha"] == sha(p))
    with np.load(p, allow_pickle=False) as z:
        a = dict(z)
    check(set(a) == {"ix", "rank", "token"})
    check(all(str(tag[k]) == str(v) for k, v in summarize(a).items()))
    return a


def digest(level, part, j, mode, batch, net):
    home = base(level, part, j)
    p = home.with_suffix(".npz")
    rec = home.with_suffix("." + mode + ".json")
    frame = dict(
        level=level,
        part=part,
        shard=j,
        code=sha(ROOT / "XPROVENCE-READ-CODE.sha256"),
        model=sha(ROOT / "XPROVENCE-MODEL-CODE.sha256"),
        stage=sha(ROOT / "XPROVENCE-CHOICE.sha256"),
        layout=sha(ROOT / "XPROVENCE-LAYOUT.sha256"),
    )
    if rec.exists():
        r = json.loads(rec.read_bytes())
        check(all(r[k] == v for k, v in frame.items()))
        a = reopen(level, part, r)
    else:
        if mode == "verify":
            check(home.with_suffix(".export.json").is_file() and p.is_file())
        a, price = collect(net, batch)
        save(p, a, mode)
        r = dict(**frame, **price, **summarize(a), sha=sha(p))
        write_local(rec, r, "export")
    check(r["tokens"] == sum(int(m.sum()) for _, _, m in batch))
    check(r["padded"] == sum(m.size for _, _, m in batch))
    check(np.array_equal(a["ix"], np.concatenate([z for z, _, _ in batch])))
    return r


def process(part, level, mode, net):
    a = lines(part)
    records = []
    start = time.perf_counter()
    for j, batch in enumerate(batches(a)):
        receipt = digest(level, part, j, mode, batch, net)
        records.append(receipt)
        print(
            mode,
            part,
            j,
            receipt["tokens"],
            round(receipt["gather_s"], 3),
            round(time.perf_counter() - start, 1),
            flush=True,
        )
    check(sum(r["tokens"] for r in records) == len(a.ids))
    check(sum(r["blocks"] for r in records) == len(a.doc))
    emit(part + "_" + mode, records, "export")
    if mode == "verify":
        for v, r in zip(records, read(part + "_export"), strict=True):
            for name in set(v) - {"gather_s", "model_s"}:
                check(str(v[name]) == r[name])


def load(part):
    lock("XPROVENCE-SCORED")
    a = lines(part)
    records = read(part + "_verify")
    score = np.full(len(a.doc), np.nan, dtype="f")
    tokens = np.full((len(a.ids), 2), np.nan, dtype="f")
    for j, r in enumerate(records):
        check(j == int(r["shard"]) and r["part"] == part)
        z = reopen(r["level"], part, r)
        t = 0
        for k, w in zip(z["ix"], z["rank"], strict=True):
            lo, hi = a.ptr[k : k + 2]
            check(np.isnan(score[k]))
            score[k] = w
            tokens[lo:hi] = z["token"][t : t + hi - lo]
            t += hi - lo
        check(t == len(z["token"]))
    check(np.isfinite(score).all() and np.isfinite(tokens).all())
    ranks = score[np.r_[True, np.diff(a.doc) > 0]]
    check(ranks.shape == (a.n,))
    return a, ranks, tokens


def run(level, act):
    import mlx.core as mx

    check(act in ("pilot", "export", "verify"))
    accept(level, act != "pilot")
    RUN.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    net = Apple(level)
    start = time.perf_counter()
    print(act, "load", round(start - t0, 3), flush=True)
    if act == "pilot":
        reports = []
        for part in PARTS:
            item = speed(net, lines(part), level, part)
            reports.append(item)
            print(part, item, flush=True)
        emit("pilot_" + level, reports, "export")
    else:
        for part in PARTS:
            process(part, level, act, net)
    print(act, "seconds", time.perf_counter() - start, "peak", mx.get_peak_memory(), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
