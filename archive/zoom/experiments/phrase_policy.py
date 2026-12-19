"""Choose on validation, retaining independent, nested and lower-compute controls."""

import argparse
import json
import time
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from src.accounts import WORDS
from src.data import OUT
from src.excerpts import Aim, chain, ribbon, solve

from .accounts_data import CAPS, books, refs
from .accounts_metrics import normalize, rouge
from .common import write
from .phrase_inputs import P


def estimates(part, arm, mode="full"):
    with np.load(P / f"output-{arm}-{mode}-{part}.npz") as f:
        ptr, y = f["ptr"], f["pred"]
    return [y[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True)]


def tiny_options():
    for runs, d in [(1, 6), (2, 5), (3, 3)]:
        for r, fee, mention, pair in product(
            [12.0, 21.0, 32.0], [0.0, 0.20] if runs > 1 else [0.0], [0.0, 0.1], [0.0, 1.0]
        ):
            for use in [1.0, 0.0]:
                yield Aim(runs, d, r, fee, mention, pair, use)


def short_options():
    for runs, d in [(3, 3), (6, 3)]:
        for r, fee, mention, pair in product(
            [72.0, 120.0, 166.0], [0.0, 1.4], [0.0, 0.15], [0.0, 0.9]
        ):
            yield Aim(runs, d, r, fee, mention, pair, 0.5)


def eval_terms(d):
    return [tuple(WORDS.findall(s.lower())) for s in d.body.split()]


def matches(terms, ids, r):
    return rouge([token for j in ids for token in terms[j]], r)


def parts(doc, ids):
    if not len(ids):
        return []
    ends = np.cumsum(doc.words)
    groups = sorted(set(np.searchsorted(ends, ids, side="right").tolist()))
    return [(int(ends[k] - doc.words[k]), int(ends[k])) for k in groups]


def sentence_ids(doc, ids):
    return [i for a, b in parts(doc, ids) for i in range(a, b)]


def score(y, tokens, reference, j, aims, required=None):
    rows = []
    for i, (z, raw, ref) in enumerate(zip(y, tokens, reference, strict=True)):
        if not ref[j]:
            continue
        row = []
        locked = required[i] if required is not None else ()
        for cfg in aims:
            ids = solve(z[:, j], cfg, CAPS[j], locked)[0]
            row.append(matches(raw, ids, ref[j]))
        rows.append(row)
    return np.mean(rows, 0)


def shared(y, tokens, refs):
    candidates = list(
        product([0.0, 0.2, 0.7], [0.0, 1.0], [0.0, 0.1], [0.5, 1.0], [16.0, 30.0], [80.0, 130.0])
    )
    results = []
    for z, raw, ref in zip(y, tokens, refs, strict=True):
        if not ref[1]:
            continue
        row = []
        for fee, link, mention, focus, t, s in candidates:
            a = Aim(1, 1, 1.0, fee, mention, link, focus)
            choices = chain(z[:, 1], a, targets=(t, s))
            row.append(
                [
                    matches(raw, result[0], r) if r else np.nan
                    for result, r in zip(choices, ref, strict=True)
                ]
            )
        results.append(row)
    vals = np.nanmean(results, 0)
    k = vals.mean(1).argmax()
    fee, pair, mention, focus, t, s = candidates[k]
    return dict(aim=asdict(Aim(1, 1, 1.0, fee, mention, pair, focus)), targets=[t, s]), vals[k]


def propose(arm):
    start = time.perf_counter()
    x = estimates("dev", arm)
    tok = [eval_terms(d) for d in books("dev")]
    tgt = [[normalize(s) for s in y] for y in refs("dev")]
    a = list(tiny_options())
    b = list(short_options())
    rank = score(x, tok, tgt, 0, a)
    table = []
    for cfg, q in zip(a, rank, strict=True):
        table.append(dict(arm=arm, view="tiny", control=0, score=q, **asdict(cfg)))
    selected = {}
    independent = score(x, tok, tgt, 1, b)
    for cfg, q in zip(b, independent, strict=True):
        table.append(dict(arm=arm, view="short", control=0, score=q, **asdict(cfg)))
    for k in [1, 2, 3]:
        j = max([i for i, cfg in enumerate(a) if cfg.runs == k], key=lambda i: rank[i])
        chosen = a[j]
        early = [solve(z[:, 0], chosen, CAPS[0])[0] for z in x]
        long = score(x, tok, tgt, 1, b, early)
        for cfg, q in zip(b, long, strict=True):
            table.append(dict(arm=arm, view="short", control=k, score=q, **asdict(cfg)))
        winner = b[long.argmax()]
        selected[str(k)] = dict(
            tiny=asdict(chosen),
            short=asdict(winner),
            free=asdict(b[independent.argmax()]),
            tiny_dev=rank[j],
            short_dev=long.max(),
            objective=(rank[j] + long.max()) / 2.0,
        )
        print(
            arm,
            "cap",
            k,
            round(rank[j], 4),
            round(long.max(), 4),
            round(independent.max(), 4),
            round(time.perf_counter() - start, 1),
            flush=True,
        )
    order, values = shared(x, tok, tgt)
    print(arm, "chain", values, round(time.perf_counter() - start, 1), flush=True)
    selected["chain"] = order
    selected["primary"] = max(["1", "2"], key=lambda key: selected[key]["objective"])
    write(f"phrase_{arm}_dev_grid", table)
    (OUT / f"phrase-{arm}.json").write_text(json.dumps(selected, indent=2) + "\n")


def settings(arm):
    return json.loads((OUT / f"phrase-{arm}.json").read_bytes())


def aims(cfg, run=None, free=False):
    picked = cfg[run or cfg["primary"]]
    return [Aim(**picked["tiny"]), Aim(**picked["free" if free else "short"])]


def paths(z, cfg, extra=True):
    make = aims(cfg)
    main = ribbon(z, make)
    view = {"strict": main, "free": ribbon(z, aims(cfg, free=True), free=True)}
    if extra:
        for cap in ["1", "2", "3"]:
            view[f"runs{cap}"] = ribbon(z, aims(cfg, cap))
        view["same_free"] = ribbon(z, make, free=True)
        for mode in ["prefix", "marginal", "word"]:
            view[mode] = chain(
                z[:, 1], Aim(**cfg["chain"]["aim"]), targets=cfg["chain"]["targets"], policy=mode
            )
        view["same_source"] = ribbon(z, [replace(v, copy=True) for v in make])
    return {k: [q[0] for q in v] for k, v in view.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=["graph", "direct", "local"])
    a = p.parse_args()
    for name in a.models:
        propose(name)
