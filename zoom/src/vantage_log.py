"""Independent receipts, replay of the shuffled service order and policy checks."""

import json
import random

import numpy as np

from .folio_data import digest, pack
from .vantage_data import HERE, require
from .vantage_vote import FIXED, GROUP, LIMIT, QUEUED, READERS
from .velocity_apply import QWEN

HOME = HERE / "ledger"


def permute(rng, methods):
    out = list(methods)
    rng.shuffle(out)
    return out


def restore_order(seed, n):
    require(n > 0)
    rng = random.Random(seed)
    writers = permute(rng, (LIMIT, 36))
    groups = []
    for queued, width, methods in ((False, 1, READERS), (True, GROUP, QUEUED)):
        for start in range(0, n, width):
            for slot, k in enumerate(permute(rng, methods)):
                groups.append((queued, start, min(n, start + width), slot, k))
    return writers, groups


def positions(article, home=HOME):
    return [home / (article.name + "." + end) for end in ("json", "npz", "receipt")]


def save(article, log, arrays, home=HOME):
    data, blocks, stamp = positions(article, home)
    require(not stamp.exists(), "Duplicate article")
    home.mkdir(exist_ok=True, parents=True)
    for f, fn in ((blocks, lambda s: np.savez(s, **arrays)), (data, lambda s: s.write(pack(log)))):
        stage = f.with_suffix(".writing")
        with stage.open("wb") as s:
            fn(s)
        stage.replace(f)
    info = dict(
        split=article.split,
        article=article.number,
        sha256=digest(data.read_bytes()),
        records=digest(blocks.read_bytes()),
        bytes=data.stat().st_size,
        trace_bytes=blocks.stat().st_size,
    )
    stage = stamp.with_suffix(".writing")
    stage.write_bytes(pack(info))
    stage.replace(stamp)


def read(article, home=HOME):
    data, blocks, stamp = positions(article, home)
    info = json.loads(stamp.read_bytes())
    require(info["article"] == article.number and info["split"] == article.split)
    for f, key, size in ((data, "sha256", "bytes"), (blocks, "records", "trace_bytes")):
        require(
            digest(f.read_bytes()) == info[key] and f.stat().st_size == info[size],
            "Broken article receipt",
        )
    with np.load(blocks, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    return json.loads(data.read_bytes()), arrays, info


def decode(log, article, lengths, expected):
    n = len(lengths)
    writers, orders = restore_order(article.seed, n)
    require(writers == [w["layers"] for w in log["build"]])
    for w in log["build"]:
        require(w["seconds"] > 0 and w["bytes"] > 0)
    require(log["native"] >= 0 and log["common"] > 0)
    streams = {("serial", k): [] for k in READERS}
    streams.update({("queue", k): [] for k in QUEUED})
    for (queue, a, b, slot, name), r in zip(orders, log["calls"], strict=True):
        require(
            (queue, a, b, slot, name)
            == tuple(r[k] for k in ("queued", "start", "end", "slot", "reader"))
        )
        require(r["seconds"] > 0 and r["tokens"] == sum(lengths[a:b]))
        require(len(r["answer"]) == b - a == len(r["stage"]))
        mode = "queue" if queue else "serial"
        require(len(streams[mode, name]) == a)
        for i, k, d in zip(range(a, b), r["answer"], r["stage"], strict=True):
            require(type(k) is int and 0 <= k < 4 and type(d) is int)
            if queue:
                require(d == (LIMIT if name in FIXED else 36))
            else:
                require(
                    d == int(expected[name][1][i]) and k == int(expected[name][0][i]),
                    "Live versus replay disagreement for " + name + " at request " + str(i),
                )
            streams[mode, name].append((k, d))
    require(all(len(s) == n for s in streams.values()))
    return {k: np.asarray(v, dtype=int).T for k, v in streams.items()}


def check(article, voter, log, arrays):
    prefix, tails = article.prefix(), article.tails()
    lengths = list(map(len, tails))
    n = len(tails)
    require(log["prefix"] == len(prefix) and log["doc"] == digest(pack(prefix)) == article.doc)
    require(
        log["questions"] == digest(pack(tails)) == article.questions
        and log["article"] == article.name
    )
    require(log["header"] == digest(pack(log["build"])))
    require(set(arrays) == {"state", "final", "small"})
    for k, shape, dtype in (
        ("state", (n, 36, QWEN.hidden), np.float16),
        ("small", (n, 36, 4), np.float32),
        ("final", (n, 4), np.float32),
    ):
        v = arrays[k]
        require(v.shape == shape and v.dtype == dtype and np.isfinite(v).all())
    per_layer = len(prefix) * 2 * 8 * 128
    require(log["common"] == LIMIT * per_layer)
    for w in log["build"]:
        require(w["bytes"] == per_layer * w["layers"] * 2)
    require(
        len(log["isolation"])
        == sum(len(g) > 1 for g in (tails[i : i + GROUP] for i in range(0, n, GROUP)))
    )
    require(all(v == 0 for v in log["isolation"]))
    expected = voter.replay(len(prefix), lengths, arrays)
    streams = decode(log, article, lengths, expected)
    drift = {k: int(np.sum(streams["serial", k][0] != streams["queue", k][0])) for k in QUEUED}
    return streams, dict(
        prefix=len(prefix),
        words=sum(lengths),
        n=n,
        common=log["common"],
        checked=n * len(READERS),
        queues=(n + GROUP - 1) // GROUP,
        isolation=len(log["isolation"]),
        tile_gap=float(abs(arrays["small"][:, -1] - arrays["final"]).max()),
        **drift,
    )
