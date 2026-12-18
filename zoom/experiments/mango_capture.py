"""Capture forecasts across open retrieval. Do not load either reader's supplied-pair panel."""

import argparse
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.guten import check
from src.mango import DECODERS, FIELDS, HOME, SPLITS, compare, file, ranges
from src.rowan_data import DATA
from src.sumac import MODES
from src.sumac_data import Memory, table
from src.sumac_net import inputs
from src.tulip import digest, save
from src.velocity_store import check_seals
from src.yew_record import available

from .ash_read import population
from .common import write
from .sumac_pairs import reader


def capture(stage):
    t = clock()
    split = "tune" if stage == "pilot" else stage
    library, items = population(stage)
    state = available(stage, library.docs, [library.queries[i] for i in items])
    ids = state.ids
    n, m = ids.shape
    check(n == (17 if stage == "pilot" else 2048) and m == 8)
    f = state.work.bank
    ptr = state.ptr.copy()
    extra = state.prior["head"].reshape(-1, 6)[:, :2].astype("i")
    out = dict(
        ids=ids,
        locator=state.prior["head"],
        prior=state.prior["prior"],
        lengths=state.prior["lengths"],
        question=state.prior["question"],
        item=items,
        fields=np.array(FIELDS),
        decoders=np.array(DECODERS),
        modes=np.array(MODES),
    )
    maple = np.log(np.maximum(1e-30, state.pred[:, :2].astype("d")))
    tokens, qp, word, dp, span = f.token, f.qp, f.word, f.dp, state.span
    del state, f
    ask = np.repeat(items, m)
    doc = ids.ravel()
    bank = Memory.load(split)
    q, d = bank.q, bank.d
    qlen, nd = bank.lengths(ask, doc)
    check(np.array_equal(tokens, d.token) and np.array_equal(dp, d.ptr))
    check(
        np.array_equal(q.token[ranges(q.ptr, items)], word)
        and np.array_equal(q.length(items), np.diff(qp))
    )
    check(np.array_equal(qlen, np.repeat(out["question"], m)) and np.array_equal(nd, np.diff(ptr)))
    with np.load(DATA / (split + "_doc.npz")) as z:
        check(np.array_equal(z["slots"], span))
    out.update(span=span, dp=d.ptr)
    seconds = clock() - t
    order = np.lexsort((doc, ask, nd))
    check(np.array_equal(np.sort(order), np.arange(len(doc))))
    scores, choices, rows = [], [], []
    for name in MODES:
        model = reader(name)
        logit = np.full_like(maple, np.nan, "f")
        utility = np.full(len(doc), np.nan, "f")
        padded = 0
        tick = clock()
        for start in range(0, len(order), 128):
            ix = order[start : start + 128]
            x = bank.inputs(ask[ix], doc[ix])
            y, s = model(*inputs(x))
            mx.eval(y, s)
            valid = x[-2]
            logit[ranges(ptr, ix)] = np.asarray(y[:, :, :2])[valid]
            utility[ix] = np.asarray(s)
            padded += valid.size
        check(np.isfinite(logit).all() and np.isfinite(utility).all())
        elapsed = clock() - tick
        scores.append(utility.reshape(n, m))
        tick = clock()
        spans = compare(maple, logit, ptr, extra)
        decoded = clock() - tick
        choices.append(spans.reshape(n, m, len(DECODERS), len(FIELDS)))
        rows.append(
            dict(
                mode=name,
                stage=stage,
                questions=n,
                passages=len(d.ptr) - 1,
                candidates=n * m,
                pieces=int(ptr[-1]),
                padded=padded,
                load=seconds,
                forecast=elapsed,
                decode=decoded,
            )
        )
        print("checked", name, n, round(elapsed, 3), round(decoded, 3), flush=True)
    out.update(scores=np.array(scores), choices=np.array(choices))
    # Conditional decisions from MAPLE are exactly the same in all three views.
    check(np.all(out["choices"][:, :, :, [0, 3], :2] == out["choices"][0:1, :, :, [0, 3], :2]))
    sources = [digest(DATA / f"{split}_{k}.npz") for k in ("query", "doc")]
    return out, [dict(**r, query=sources[0], document=sources[1]) for r in rows]


def run(stage, action):
    check_seals(
        "MANGO-PLAN",
        "MANGO-RISK-PLAN",
        "MANGO-CORE",
        "MANGO-CAPTURE-CODE",
        "YEW-" + stage.upper(),
        "YEW-CORE",
        "SUMAC-CHECK-CODE",
        "SUMAC-NET",
        *["SUMAC-" + mode.upper() + "-TRAINED" for mode in MODES],
    )
    mx.set_cache_limit(160 * 1024**2)
    if action == "verify":
        check_seals("MANGO-" + stage.upper() + "-VIEWS")
    HOME.mkdir(exist_ok=True, parents=True)
    out, records = capture(stage)
    check(action == "export" or file(stage).exists())
    sha = save(file(stage), out)
    rows = [dict(**r, bytes=file(stage).stat().st_size, sha=sha) for r in records]
    key = "mango_" + stage + "_forecasts"
    if action == "export":
        write(key, rows)
    for a, b in zip(rows, table(key), strict=True):
        check(all(str(v) == b[k] for k, v in a.items() if k not in ("load", "forecast", "decode")))
    print("verified", stage, action, sha, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=SPLITS)
    p.add_argument("action", choices=("export", "verify"))
    args = p.parse_args()
    run(args.stage, args.action)
