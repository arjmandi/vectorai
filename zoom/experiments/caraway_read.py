"""CPU, full float32, explicit masks, direct-fit common candidate list."""

import sys
from itertools import islice
from time import perf_counter as clock

import numpy as np

from src.caraway import TRAIN, records
from src.caraway_features import pages
from src.caraway_rank import LIMIT, located, observation
from src.caraway_reader import BOUNDARY, WordReader, captured, collect, network, path
from src.guten import check
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def bundles():
    return zip(records("source"), records("observations"), records("rank"), strict=True)


def candidates(z, j, s, obs, ranks, offset, verify=False):
    a, b = obs["ptr"][j : j + 2]
    items = ranks["selected"][j]
    check((a, b) == tuple(ranks["ptr"][j : j + 2]))
    return z.inputs(s, j - offset, obs["point"][a:b], items, verify)


def pilot(z, net):
    r, t, m = next(bundles())
    d = observation(t)
    ranks = located(m)
    items = []
    end = 0
    for j, (s, k, _) in enumerate(pages(r)):
        if k != "fit":
            continue
        samples = list(candidates(z, j, s, d, ranks, 0, True))
        items.extend(samples)
        end = j + 1
        if len(items) >= 128:
            break
    check(r["split"] == TRAIN and len(items) >= 128)
    result, details = collect(net, items[:128], end * LIMIT, True)
    check(details["compared"] == 2 * details["used"] and np.isfinite(result["score"]).all())
    print(details, flush=True)
    return [details]


def replay_capture(row):
    x = captured(row)
    data = x["data"]
    limits = x["ptr"]
    valid = data[:, 2] > 0
    check(np.array_equal(np.diff(limits), data[:, 1] - data[:, 0]))
    check((data[valid, 2] <= 256).all() and (data[valid, 5] >= data[valid, 2]).all())
    check((data[~valid] == 0).all() and (x["null"][~valid] == 0).all())
    lengths = np.cumsum(np.r_[0, x["sizes"]], dtype="i")
    check(np.array_equal((np.diff(lengths[limits]))[valid], (data[:, 2] - 1 - data[:, 3])[valid]))
    check((x["score"][x["sizes"] == 0] == -10000.0).all() and np.isfinite(x["score"]).all())
    check(
        int(data[:, 2].sum()) == int(row["used"])
        and int(data[:, 5].sum()) == int(row["padded"])
        and (data[:, 4] > 60).sum() == int(row["qtrunc"])
    )
    return x


def take(z, net, which):
    result = []
    total = 0
    for r, t, m in bundles():
        check(r["shard"] == t["shard"] == m["shard"])
        if r["split"] != which:
            continue
        d = observation(t)
        ranks = located(m)
        queue = pages(r)
        for block, offset in enumerate(range(0, int(r["n"]), BOUNDARY)):
            st = clock()
            buf = list(islice(queue, BOUNDARY))
            slots = len(buf) * LIMIT
            samples = []
            for j, (s, k, _) in enumerate(buf):
                if k == "excluded":
                    continue
                samples.extend(candidates(z, offset + j, s, d, ranks, offset, block == 0 and j < 2))
            f = path(r["shard"], block)
            if f.exists():
                with np.load(f) as u:
                    prev = u["data"]
                    check(
                        (prev[:, 2] > 0).sum() == len(samples)
                        and all(
                            tuple(prev[item.slot, :5])
                            == (item.begin, item.end, len(item.ids), item.prefix, item.query)
                            for item in samples
                        )
                    )
                    sizes = u["sizes"]
                    check(
                        np.array_equal(
                            sizes,
                            np.concatenate([item.sizes for item in samples]) if samples else [],
                        )
                    )
                    detail = dict(
                        reads=len(samples),
                        words=len(sizes),
                        used=int(prev[:, 2].sum()),
                        padded=int(prev[:, 5].sum()),
                    )
                    h = digest(f)
            else:
                x, detail = collect(net, samples, slots)
                h = save(f, x)
            row = {k: detail[k] for k in ("reads", "words", "used", "padded")}
            row.update(
                shard=r["shard"],
                block=block,
                offset=offset,
                pages=len(buf),
                skipped=sum(k == "excluded" for _, k, _ in buf),
                qtrunc=sum(v.query > 60 for v in samples),
                bytes=f.stat().st_size,
                sha=h,
            )
            replay_capture(row)
            result.append(row)
            total += len(samples)
            print(
                r["shard"],
                block,
                offset,
                total,
                row["reads"],
                row["used"],
                row["padded"],
                round(clock() - st, 3),
                flush=True,
            )
        check(next(queue, None) is None)
    return result


def run(which, action):
    check(which in ("pilot", "train", "validation") and action in ("export", "verify"))
    check_seals(
        "CARAWAY-READ-PLAN",
        "CARAWAY-READ-CODE",
        "CARAWAY-OBSERVATIONS",
        "CARAWAY-RANKINGS",
        "CARAWAY-SOURCES",
    )
    if which != "pilot":
        check_seals("CARAWAY-READ-PILOT", "CARAWAY-PRECISION-PLAN")
    if action == "verify":
        check_seals("CARAWAY-READ-" + which.upper())
    name = "read_" + which
    if which == "pilot":
        data = pilot(WordReader(), network())
        if action == "verify":
            for k, v in data[0].items():
                check(abs(float(records(name)[0][k]) - v) < 1e-8)
    elif action == "export":
        data = take(WordReader(), network(), which)
    else:
        data = records(name)
        for r in data:
            replay_capture(r)
    if action == "export":
        write("caraway_" + name, data)
    if which != "pilot":
        check(sum(int(r["pages"]) for r in data) == (4284 if which == TRAIN else 7830))
        check(sum(int(r["skipped"]) for r in data) == (782 if which == TRAIN else 0))
    print(
        "verified",
        which,
        action,
        len(data),
        sum(int(r["reads"]) for r in data),
        sum(int(r["used"]) for r in data),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
