"""Reference-free selection of a fixed physical answer at every observation level."""

import numpy as np

from .guten import check
from .kapok import ARMS
from .kapok_features import SINGLE
from .kapok_learn import CASES, MODEL_KEYS, ROUNDS, base, predict, stages

HEADS = tuple(k + "_margin" for k in SINGLE)
RAW = ("cross_margin", *(k + "_margin" for k in ARMS), *HEADS, *(k + "_appearance" for k in ARMS))
RULES = tuple(
    (col, p, one)
    for col in RAW
    for p in (0.0, 0.5, 1.0)
    for one in ((False, True) if col in HEADS else (False,))
)
VOTE = ("readers", "leaders", "witnesses", "selected_windows", "occurrences", "location")
DIRECT = (
    "prior_evidence",
    *(f"{col}_{int(2 * p)}" + ("_single" if one else "") for col, p, one in RULES),
    *(k + post for k in VOTE for post in ("", "_cross")),
)
METHODS = (*MODEL_KEYS, *DIRECT)
COLUMNS = ("posterior", "raw")
L = len(MODEL_KEYS)


def controls(batch):
    loc = batch.column("loc_context").astype("d").clip(1.0e-6, 1.0 - 1.0e-6)
    odds = np.log(loc) - np.log1p(-loc)
    one = batch.column("parts") == 1
    check(np.logical_or.reduceat(one, batch.ptr[:-1]).all())
    scores = [base(batch, "evidence")]
    for col, alpha, only in RULES:
        v = batch.column(col).astype("d") + alpha * odds
        if only:
            v[~one] = -np.inf
        scores.append(v)
    margin = batch.column("cross_margin").astype("d")
    for k in VOTE:
        v = odds if k == "location" else batch.column(k).astype("d")
        scores.extend([v, v + 0.1 * margin])
    check(len(scores) == len(DIRECT))
    return np.column_stack(scores)


def learn(batch, tools):
    check(tuple(tools) == CASES)
    out = np.empty((len(batch.x), L), "d")
    for j, c in enumerate(CASES):
        v = stages(batch, tools[c], c[1])
        out[:, j * len(ROUNDS) : (j + 1) * len(ROUNDS)] = v
        # Independently predict each full prefix on the first physical question.
        first = slice(0, batch.ptr[1])
        from .kapok_inputs import Batch

        one = Batch(
            batch.names, batch.ptr[:2], batch.x[first], batch.support[first], batch.outer[first]
        )
        for h, n in enumerate(ROUNDS):
            q = predict(one, tools[c], c[1], n)
            check(np.max(np.abs(q - v[first, h])) < 1.0e-10)
    return out


def choice(scores, ptr):
    """Report one top physical option, retaining the zero outside logit in the normalizer."""
    check(ptr[0] == 0 and ptr[-1] == len(scores) and (np.diff(ptr) > 0).all())
    check(not np.isnan(scores).any())
    ids = []
    data = []
    for a, z in zip(ptr[:-1], ptr[1:], strict=True):
        x = scores[a:z]
        ix = x.argmax(0)
        high = x[ix, np.arange(x.shape[1])]
        check(np.isfinite(high).all())
        top = np.maximum(0.0, high)
        logz = top + np.log(np.exp(-top) + np.exp(x - top).sum(0))
        data.append(np.stack([high - logz, high], axis=1))
        ids.append(ix)
    return np.asarray(ids, "i2"), np.asarray(data, "d")


def application(batch, tools):
    learned = learn(batch, tools)
    scores = np.column_stack([learned, controls(batch)])
    ids, s = choice(scores, batch.ptr)
    return dict(
        logits=learned,
        choice=ids,
        scores=s,
        outer=batch.outer,
        support=batch.support,
        ptr=batch.ptr,
    )


def verify(d):
    check(set(d) == {"ptr", "logits", "support", "outer", "choice", "scores"})
    n = len(d["ptr"]) - 1
    count = np.diff(d["ptr"])
    m = len(d["logits"])
    check(d["ptr"][0] == 0 and d["ptr"][-1] == m and (count >= 1).all())
    check(
        d["choice"].shape == (n, len(METHODS))
        and d["scores"].shape == (n, len(METHODS), len(COLUMNS))
    )
    check((d["choice"] >= 0).all() and (d["choice"] < count[:, None]).all())
    check(d["support"].shape == (m,) and d["outer"].shape == (m, 2) and (d["support"] > 0).all())
    check((d["outer"][:, 1] > d["outer"][:, 0]).all() and d["logits"].shape == (m, L))
    check(np.isfinite(d["scores"]).all() and np.isfinite(d["logits"]).all())
    check((d["scores"][:, :, 0] <= 0.0).all())
    i, x = choice(d["logits"], d["ptr"])
    check(
        np.array_equal(i, d["choice"][:, :L])
        and np.allclose(x, d["scores"][:, :L], rtol=0.0, atol=1.0e-12)
    )
    return d
