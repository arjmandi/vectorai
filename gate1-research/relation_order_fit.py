"""Public neighbor counts for causal region coding. Validate on a development packet."""

import json
from time import perf_counter as clock

import numpy as np
from qa_rate import combine
from qa_wire import SIZE
from relation_fit import FIT
from relation_news import corpus
from relation_order import TAGS, compress, expand
from relation_wire import read
from surface_fit import CACHE, ROOT, checked
from surface_public import LAST
from surface_regions import load
from turn_public import assets

from common import digest, save_json, verify

BANK = CACHE / "relation-order.npz"
SPEC = ROOT / "relation-order.json"


def loaded():
    with np.load(verify(BANK, json.loads(SPEC.read_text())["sha256"]), allow_pickle=False) as t:
        return dict(t)


def fit(groups, ids):
    lookup = np.full(LAST, -1, int)
    i, j = np.where(groups > 0)
    lookup[groups[i, j]] = i
    g = lookup[ids]
    assert g.min() >= 0
    pair = g[:-1] * SIZE + g[1:]
    freq = np.bincount(pair, minlength=SIZE * SIZE).reshape(SIZE, SIZE)
    return np.cumsum(np.column_stack([np.zeros(SIZE, int), freq]), axis=1)


def main():
    p = combine({**load(), **assets()})
    ids = corpus(checked())[:FIT]
    start = clock()
    order = fit(p["groups"], ids)
    np.savez_compressed(BANK, order=order)
    elapsed = clock() - start
    p["order"] = order
    pilot = json.loads((ROOT / "relation-pilot.json").read_text())
    w = verify(
        CACHE / "relation-pilot" / "repeat", pilot["outcomes"]["repeat"]["sha256"]
    ).read_bytes()
    g = read(w, p)["g"]
    costs = []
    for tag in TAGS:
        t = clock()
        blob = compress(g, p, tag)
        encoding = clock() - t
        t = clock()
        decoded = expand(blob, len(g), p, tag)
        decoding = clock() - t
        np.testing.assert_array_equal(g, decoded)
        costs.append(dict(tag=tag, bytes=len(blob), write_s=encoding, read_s=decoding))
        print(tag, len(blob), round(encoding, 3), round(decoding, 3), flush=True)
    save_json(
        SPEC,
        dict(
            n=len(g),
            train=len(ids),
            fit_s=elapsed,
            sha256=digest(BANK),
            bytes=BANK.stat().st_size,
            memory=order.nbytes,
            costs=costs,
        ),
    )


if __name__ == "__main__":
    main()
