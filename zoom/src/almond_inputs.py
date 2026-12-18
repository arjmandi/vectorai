"""Label-free capture of full-page candidate crops. No human targets are used here."""

import csv
from collections import Counter

import numpy as np
import orjson

from .almond import HOME, LINK, admit, exclusions, reasons
from .caraway import encode, original, pack
from .caraway_features import features
from .caraway_rank import FAMILY, LIMIT, machine, rankings, shortlist
from .caraway_reader import SIZE, WordReader
from .data import RESULTS
from .guten import check
from .tulip import digest, save


def environment():
    with (RESULTS / "almond_exclusions.csv").open() as f:
        check(digest(LINK) == next(csv.DictReader(f))["sha"])
    return WordReader(), [machine(family, -1) for family in FAMILY], exclusions()


def select(s, models):
    names, cuts, x, points, _ = features(s)
    pred = np.zeros((len(x), len(models)), dtype="f8")
    for j, (model, k) in enumerate(zip(models, cuts, strict=True)):
        check(model.num_feature() == k)
        if len(x):
            pred[:, j] = model.predict(np.ascontiguousarray(x[:, :k]), num_threads=1)
    use = shortlist(rankings(names, x, pred))
    check(len(use) == min(LIMIT, len(x)))
    pos = np.full(LIMIT, -1, "i")
    pos[: len(use)] = use
    priors = np.full((LIMIT, len(models)), -1, "f")
    priors[: len(use)] = pred[use]
    return pos, points, priors


def arrays(rows, views):
    # slot is local to the page. Store the candidate index too.
    return dict(
        id=np.asarray([h[0] for h in rows], "S64"),
        title=np.asarray([h[1] for h in rows], "S64"),
        hold=np.asarray([h[2] for h in rows], bool),
        shared=np.asarray([h[3] for h in rows], bool),
        selected=np.asarray([h[4] for h in rows], "i"),
        prior=np.asarray([h[5] for h in rows], "f"),
        ptr=np.cumsum([0, *[h[6] for h in rows]], dtype="i"),
        tokens=np.concatenate([np.asarray(v.ids, "u2") for v in views]),
        parts=np.cumsum([0, *[len(v.ids) for v in views]], dtype="i"),
        length=np.concatenate([v.sizes for v in views]).astype("u1"),
        words=np.cumsum([0, *[len(v.sizes) for v in views]], dtype="i"),
        crop=np.array([[v.slot, v.begin, v.end, v.prefix] for v in views], "i"),
    )


def audit(x):
    n = len(x["id"])
    slots, b, e, p = x["crop"].T
    groups = np.repeat(np.arange(n), np.diff(x["ptr"]))
    check(len(groups) == len(x["crop"]) and len(set(x["id"])) == n)
    check(x["selected"].shape == (n, LIMIT) and (x["selected"][groups, slots] >= 0).all())
    check(
        (np.diff(groups * LIMIT + slots) > 0).all() and (slots >= 0).all() and (slots < LIMIT).all()
    )
    check(x["prior"].shape == (n, LIMIT, len(FAMILY)) and np.isfinite(x["prior"]).all())
    for names in [("tokens", "parts"), ("length", "words")]:
        d, ptr = (x[t] for t in names)
        check(
            len(ptr) == len(slots) + 1
            and ptr[0] == 0
            and ptr[-1] == len(d)
            and (np.diff(ptr) > 0).all()
        )
    a = x["parts"][:-1]
    check((np.diff(x["words"]) == e - b).all() and (b >= 0).all())
    check(
        (
            np.add.reduceat(x["length"].astype("i"), x["words"][:-1]) + p + 1 == np.diff(x["parts"])
        ).all()
    )
    check((np.diff(x["parts"]) <= SIZE).all() and (p >= 2).all() and (x["tokens"][a] == 101).all())
    check((x["tokens"][a + p - 1] == 102).all() and (x["tokens"][x["parts"][1:] - 1] == 102).all())


def paths(shard):
    return [HOME / (shard + "-" + name) for name in ("input.npz", "targets.npz", "counts.json")]


def capture(batches, env, seen, raw_marks, shard):
    reader, models, excluded = env
    rows, views = [], []
    skip = Counter()
    with raw_marks.open("xb") as f:
        for batch in batches:
            for raw in batch.to_pylist():
                s, g = pack(raw)
                why, case = admit(s, reader, excluded, seen)
                skip[why] += 1
                if case is None:
                    continue
                chosen, points, priors = select(s, models)
                samples = list(reader.inputs(s, 0, points, chosen, independent=len(rows) % 97 == 0))
                check(all(max(v.ids) < 65536 and int(max(v.sizes)) < 256 for v in samples))
                rows.append((*case, chosen, priors, len(samples)))
                views.extend(samples)
                # Opaque spool, opened for scoring only after the input digest exists.
                encode(f, [s["id"], s["candidates"], original(s)[1], g])
    check(len(rows) == skip["admitted"])
    x = arrays(rows, views)
    audit(x)
    h = save(paths(shard)[0], x)
    return x, dict(shard=shard, **reasons(skip), input=h)


def reopen(shard):
    f, g, r = paths(shard)
    d = orjson.loads(r.read_bytes())
    check(
        d["panel"]["shard"] == shard
        and d["panel"]["input"] == digest(f)
        and d["panel"]["targets"] == digest(g)
    )
    with np.load(f) as z, np.load(g) as y:
        x, t = dict(z), dict(y)
    audit(x)
    return x, t, d
