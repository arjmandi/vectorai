"""Lockstep readers at the same page coordinates, without access to annotations."""

import numpy as np

from .almond_read import blocks, key
from .caraway import TEST, TRAIN
from .caraway_reader import BOUNDARY, captured
from .chervil import stream
from .cumin_read import enroll
from .guten import check
from .lupine_answer import COLUMNS, MISSING
from .oregano import ARMS, K
from .oregano_answer import RULES, TAGS
from .oregano_read import reopen, restored
from .sumac_data import table
from .velocity_store import check_seals


def observed(part):
    check(part in ("fit", "val", "eval"))
    split = TEST if part == "eval" else TRAIN
    check_seals(
        "OREGANO-READ-PLAN",
        "OREGANO-READ-CODE",
        "OREGANO-FIELD",
        "OREGANO-ANSWER-PLAN",
        "OREGANO-ZOOM-PLAN",
        "CARAWAY-READ-" + split.upper(),
        "CARAWAY-SCOPES",
        "CARAWAY-SOURCES",
        "CARAWAY-RANKINGS",
        *[f"OREGANO-{m.upper()}-READ-{split.upper()}" for m in ARMS],
    )
    lookup = {}
    ledgers = [table(f"oregano_{m}_read_{split}") for m in ARMS]
    for (a, b), *rows in zip(blocks(split), *ledgers, strict=True):
        check(all(key(a) == key(r) and b["inputs"] == r["inputs"] for r in rows))
        check(key(a) not in lookup)
        lookup[key(a)] = a, rows
    current = None
    for p in stream(part):
        k = (p.shard, p.j // BOUNDARY)
        if current != k:
            a, rows = lookup[k]
            saved = captured(a)
            block = [restored(saved, reopen(r, m)) for r, m in zip(rows, ARMS, strict=True)]
            current = k
        yield [enroll(p, x) for x in block]


def validate(data, n):
    check(tuple(data["tags"]) == TAGS and tuple(data["columns"]) == COLUMNS)
    z = data["sizes"]
    check(
        z.shape == (n, len(TAGS)) and data["word"].shape == data["source"].shape == (*z.shape, K, 2)
    )
    check((z >= 0).all() and (z <= K).all())
    on = z > 0
    check((on == on[:, :1]).all() and np.all(z[:, RULES.index("single") :: len(RULES)] <= 1))
    w = data["witnesses"]
    check(w.shape == z.shape and (w[~on] == -1).all() and ((w[on] >= 0) & (w[on] < 16)).all())
    x = data["scores"]
    check(
        x.shape == (*z.shape, 2)
        and np.isfinite(x).all()
        and (x[~on] == MISSING).all()
        and (x[on, 0] <= 1e-8).all()
    )
    check(
        data["costs"].shape == z.shape
        and (data["costs"][~on] == -1).all()
        and (data["costs"][on] >= z[on]).all()
    )
    for k in ("word", "source"):
        left = np.arange(K) < z[:, :, None]
        check((data[k][~left] == -1).all())
        pairs = data[k][left]
        check((pairs[:, 0] >= 0).all() and (pairs[:, 1] > pairs[:, 0]).all())
    return data
