"""Learn from only the title-held-out fitting records."""

import csv
import sys
from time import perf_counter as clock

import numpy as np

from src.caraway import BASE, TRAIN, path, read, records
from src.caraway_features import pages
from src.caraway_labels import Truth, in_view, literal, visible_gold
from src.caraway_rank import params
from src.chervil import FAMILIES, LONG, SHORT, assemble, original_spans, stream
from src.data import RESULTS
from src.guten import check
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def labels():
    for r in records("source"):
        if r["split"] != TRAIN:
            continue
        gold = read(path(r["shard"], "gold"), r["gold"])
        for j, ((s, k, _), g) in enumerate(zip(pages(r), gold, strict=True)):
            if k == "fit":
                yield r["shard"], j, s["id"], Truth.make(s, g, k)


def targets(page, v, t):
    text = visible_gold(t, page.ids)[0]
    long = []
    short = []
    for i, j in enumerate(page.chosen):
        address = tuple(page.cs[j, :2])
        good = address in t.long
        a, b = page.info["data"][i, :2]
        inside = bool(b > a and in_view([(a, b)], text.values()))
        long.append((good, inside, good and 1 in t.short, good and 0 in t.short))
    for prop in v.guesses:
        address = original_spans(page.ids, prop.part)
        check(address == literal(page.ids, prop.part))
        ok = address in t.short
        inside = in_view(prop.part, text.values())
        check(not ok or inside)
        short.append((ok, inside))
    return np.array(long, dtype="i1").reshape(-1, len(LONG)), np.array(short, dtype="i1").reshape(
        -1, len(SHORT)
    )


def collect():
    n = 0
    data = [[], []]
    keep = [[], []]
    sizes = []
    ends = None
    for page, (shard, j, id_, t) in zip(stream("fit"), labels(), strict=True):
        check((page.shard, page.j, page.s["id"]) == (shard, j, id_))
        n += 1
        v = assemble(page)
        if v is None:
            sizes.append([0, 0])
            continue
        a, b = targets(page, v, t)
        if len(v.tokens):
            if ends is None:
                ends = v.ends
            check(ends == v.ends)
            data[1].append(v.tokens)
            keep[1].append(b)
        data[0].append(v.longs)
        keep[0].append(a)
        sizes.append([len(a), len(b)])
        if n % 250 == 0:
            print("inputs", n, shard, j, flush=True)
    check(n == 2615)
    return dict(
        longs=np.concatenate(data[0]),
        answers=np.concatenate(data[1]),
        big=np.concatenate(keep[0]),
        small=np.concatenate(keep[1]),
        sizes=np.array(sizes, "i"),
        cuts=np.array(ends, "i"),
    )


def fit(x, y, name, family):
    import lightgbm as lgb

    p = params()
    rounds = 60 if name in ("yes", "no") else 120
    lgbdata = lgb.Dataset(x, label=y)
    net = lgb.train(p, lgbdata, num_boost_round=rounds)
    f = BASE / f"chervil-{family}-{name}.txt"
    body = net.model_to_string().encode()
    if not f.exists():
        with f.open("xb") as out:
            out.write(body)
    check(f.read_bytes() == body and net.current_iteration() == rounds)
    return dict(
        family=family,
        task=name,
        n=len(y),
        positive=int(y.sum()),
        variables=x.shape[1],
        trees=rounds,
        bytes=len(body),
        sha=digest(f),
    )


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "CHERVIL-PLAN",
        "CHERVIL-FIT-PLAN",
        "CHERVIL-CORE",
        "CHERVIL-FIT-CODE",
        "CARAWAY-READ-TRAIN",
        "CARAWAY-RANKINGS",
        "CARAWAY-OBSERVATIONS",
        "CARAWAY-SCOPES",
    )
    if action == "verify":
        check_seals("CHERVIL-FITTED")
    f = BASE / "chervil-fit.npz"
    d = collect()
    h = save(f, d)
    print("verified inputs", h, flush=True)
    seen = [
        dict(
            n=len(d["sizes"]),
            longs=len(d["longs"]),
            shorts=len(d["answers"]),
            parents=int(np.count_nonzero(d["sizes"][:, 0])),
            children=int(np.count_nonzero(d["sizes"][:, 1])),
            bytes=f.stat().st_size,
            sha=h,
        )
    ]
    data = []
    for j, (group, features, truth) in enumerate(
        [(LONG, "longs", "big"), (SHORT, "answers", "small")]
    ):
        x = d.pop(features)
        y = d.pop(truth)
        check(len(x) == len(y) and len(group) == y.shape[1] and np.isfinite(x).all())
        for family in FAMILIES:
            cut = d["cuts"][j] if family == "direct" else x.shape[1]
            z = np.ascontiguousarray(x[:, :cut])
            for i, name in enumerate(group):
                t = clock()
                result = fit(z, y[:, i], name, family)
                data.append(result)
                print(
                    family,
                    name,
                    len(y),
                    result["positive"],
                    result["variables"],
                    round(clock() - t, 3),
                    flush=True,
                )
    for k, out in [("inputs", seen), ("fit", data)]:
        name = "chervil_" + k
        if action == "export":
            write(name, out)
        else:
            with (RESULTS / (name + ".csv")).open() as stream_:
                for a, b in zip(out, csv.DictReader(stream_), strict=True):
                    check(all(str(v) == b[u] for u, v in a.items()))
    print("verified", action, len(data))


if __name__ == "__main__":
    run(sys.argv[1])
