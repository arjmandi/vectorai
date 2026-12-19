"""Replay all 246 answer rules and preserve title alignment for paired comparisons."""

import hashlib
import sys

import numpy as np

from src import borage, chervil_store
from src.almond_pair import arrays
from src.almond_panel import READERS
from src.caraway import normalized
from src.caraway_stats import aggregate, group_ids, ordered
from src.chervil_labels import tags
from src.data import CACHE, RESULTS
from src.guten import check
from src.lupine_answer import decode
from src.lupine_grade import DIRECT, GRADE, HEAD, HISTORICAL, RAW, header, original
from src.sumac_data import table
from src.tarragon_stats import PANELS, SIZES
from src.tulip import digest, save
from src.velocity_store import check_seals

from . import chervil_decide
from .almond_history import check_source, reopen
from .common import write
from .fennel_choose import accepted
from .lupine_read import restore


def path(part):
    check(part in ("val", "eval"))
    return CACHE / f"lupine-{part}-past.npz"


def historical(part):
    banks = [chervil_decide.from_file(part), *[borage.from_file(part, k) for k in READERS[1:]]]
    thresholds = [chervil_decide.thresholds(), *[borage.thresholds(k) for k in READERS[1:]]]
    raw = np.stack([z["choices"][:, :, 1] for z in banks], axis=1)
    used = np.stack(
        [accepted(z, t)[:, :, 1] for z, t in zip(banks, thresholds, strict=True)], axis=1
    )
    return raw, used


def collect(part):
    recent = restore(part)
    sources = [chervil_store.requests(part), *[borage.requests(part, r) for r in READERS[1:]]]
    raw, issued = historical(part)
    labels = []
    flags = []
    result = []
    heads = []
    m = hashlib.sha256()
    for i, (*entries, mark) in enumerate(zip(*sources, tags(part), strict=True)):
        s, u, title, seen, t = mark
        ref = entries[-1]
        for x in entries:
            check(
                (x.shard, x.j, normalized(x.title)) == (s, u, title) and x.question == ref.question
            )
            check(np.array_equal(x.ids, ref.ids) and np.array_equal(x.bits, ref.bits))
        m.update(f"{s}:{u}:{len(ref.ids)}\n".encode())
        m.update(ref.question.encode())
        m.update(np.asarray(ref.ids, "<i8").tobytes())
        decode(ref.ids, *[recent[k][i] for k in ("word", "source", "sizes")])
        labels.append(title)
        flags.append(seen)
        heads.append(header(t))
        result.append(original(entries, raw[i], issued[i], t))
        if (i + 1) % 500 == 0:
            print("confirmed", part, i + 1, flush=True)
    check(str(recent["records"]) == m.hexdigest())
    a, b, c = zip(*result, strict=True)
    return dict(
        head=np.asarray(heads, "i1"),
        groups=group_ids(labels),
        flags=np.asarray(flags, bool),
        past_raw=np.asarray(a, bool),
        past=np.asarray(b, bool),
        verdict=np.asarray(c, bool),
        records=recent["records"],
    )


def validate(part, d):
    n, books = SIZES[part]
    check(len(set(d["groups"])) == books and d["head"].shape == (n, len(HEAD)))
    check(d["past_raw"].shape == (n, len(HISTORICAL), len(RAW)))
    check(d["past"].shape == (n, len(HISTORICAL), len(GRADE)) and DIRECT.sum() == 210)
    check((d["past_raw"][:, :, 2:] <= d["past_raw"][:, :, :1]).all())
    check((d["past_raw"][:, :, 2:-1] <= d["past_raw"][:, :, 3:]).all())
    flags = d["flags"]
    old = reopen(part)
    with np.load(RESULTS / f"almond_{part}_joint.npz") as f:
        for k, sub in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
            head, qa, _ = arrays(f[k], old[k].shape[1])
            expected = ordered(np.column_stack([head, qa[:, :, :, 1, :].reshape(len(head), -1)]))
            actual = np.column_stack(
                [d["head"][sub, :4], d["past"][sub, :, :2].reshape(sub.sum(), -1)]
            )
            check(np.array_equal(ordered(aggregate(group_ids(d["groups"][sub]), actual)), expected))
    return d


def read(part):
    check_seals("LUPINE-" + part.upper() + "-PRIOR")
    f = path(part)
    check(digest(f) == table(f"lupine_{part}_prior")[0]["sha"])
    with np.load(f) as z:
        return validate(part, dict(z))


def run(part, action):
    check(action in ("export", "verify", "replay"))
    check_source(part)
    check_seals(
        "LUPINE-ANSWER",
        "LUPINE-GRADE",
        "LUPINE-PREVIOUS-CODE",
        "LUPINE-READ-CODE",
        "ALMOND-" + part.upper() + "-JOINT",
        "ALMOND-PAIR-CODE",
        "ALMOND-HISTORY-CODE",
        *[
            r.upper().replace("_", "-") + "-" + part.upper() + "-" + k
            for r in READERS
            for k in ("SCORES", "CHOICES")
        ],
    )
    if action == "replay":
        read(part)
        return
    if action == "verify":
        check_seals("LUPINE-" + part.upper() + "-PRIOR")
        check(path(part).exists())
    y = validate(part, collect(part))
    sha = save(path(part), y)
    rows = [
        dict(
            part=part,
            n=len(y["head"]),
            titles=len(np.unique(y["groups"])),
            decisions=len(HISTORICAL),
            direct=int(DIRECT.sum()),
            verdict=int(y["verdict"][:, 0].sum()),
            records=str(y["records"]),
            sha=sha,
        )
    ]
    key = f"lupine_{part}_prior"
    if action == "export":
        write(key, rows)
    check(table(key) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", part, action, sha, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
