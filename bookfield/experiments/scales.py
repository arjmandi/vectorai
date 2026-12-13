"""Measure intentional semantic order against the same order stored as a direct index."""

import json
import re

import numpy as np
import torch

from src.memory import get_level
from src.scale import ordered_symbols, scaled_table, timeline

from .common import BOOKS, DATA, OUT, RESULTS, dump, labels, token, write
from .summaries import event_ids


def parse(answer, start, end):
    ans = []
    for number in re.findall(r"(?<![\w.])-?\d+(?![\w.])", answer):
        a = int(number)
        if start <= a < end and a not in ans:
            ans.append(a)
    return ans[:4]


def ordered(chunk, priority):
    # Fill missing picks and later levels by bisecting gaps in the narrative.
    order = list(priority)
    if not order:
        order = [int(chunk[len(chunk) // 2])]
    while len(order) < len(chunk):
        d = np.abs(chunk[:, None] - np.asarray(order)).min(1)
        order.append(int(chunk[d.argmax()]))
    return np.array(order)


def assign(n, order):
    level = np.zeros(n, dtype="u1")
    for o in order:
        level[o] = np.ceil(np.log2(np.arange(1, len(o) + 1))).astype("u1")
    return level


def main():
    torch.set_num_threads(3)
    prompts = json.loads((DATA / "salience_prompts.json").read_text())
    answers = json.loads((RESULTS / "salience_llm.json").read_text())
    assert len(prompts) == len(answers) == 24
    rows = []
    notes = []
    examples = {}
    controls = []
    for book in BOOKS:
        m = get_level(book)
        events = labels(book, "events")
        labels_here = []
        for i, p in enumerate(prompts):
            if p["book"] != book:
                continue
            rec = answers[i]
            assert rec["row"] == i
            choices = parse(rec["answer"], p["start"], p["end"])
            notes.append(
                dict(
                    book=book,
                    chunk=p["chunk"],
                    valid=len(choices),
                    choices=" ".join(map(str, choices)),
                )
            )
            labels_here.append(choices)
        chunks = np.array_split(np.arange(len(m.code)), 12)
        orders = {
            "language": [ordered(c, picks) for c, picks in zip(chunks, labels_here, strict=True)],
            "midpoint": [ordered(c, []) for c in chunks],
        }
        centroid = m.params(m.centre())[0]
        orders["centrality"] = [c[np.argsort(-centroid[c], kind="stable")] for c in chunks]
        rng = np.random.default_rng(998)
        with np.load(OUT / f"{book}-lexical.npz") as data:
            offset = data["offsets"].astype(int)
        original = token(book, "ids")
        for method, order in orders.items():
            levels = assign(len(m.code), order)
            np.save(
                OUT / f"{book}-bands.npy"
                if method == "language"
                else RESULTS / f"{book}-{method}.npy",
                levels,
            )
            previous = set()
            for j in range(7):
                intervals = 2**j
                pick, local, ids = ordered_symbols(book, levels, intervals)
                direct = np.flatnonzero(levels <= j)
                assert np.array_equal(direct, pick)
                assert set(pick) >= previous
                previous = set(pick)
                targets = np.concatenate([original[offset[a] : offset[a + 1]] for a in pick])
                assert np.array_equal(targets, ids)
                event = event_ids(pick, events)
                rows.append(
                    dict(
                        book=book,
                        ordering=method,
                        intervals=intervals,
                        returned=len(pick),
                        tokens=len(ids),
                        matches=int(sum(targets == ids)),
                        events=len(event),
                        event_ids=" ".join(map(str, event)),
                        agrees_direct=int(np.array_equal(direct, pick)),
                    )
                )
        examples[book] = timeline(book, 1)
        for intervals in [1, 2, 4, 8]:
            mont = []
            for _ in range(1000):
                subset = np.concatenate([rng.choice(c, intervals, replace=False) for c in chunks])
                mont.append(len(event_ids(subset, events)))
            controls.append(
                dict(
                    book=book,
                    intervals=intervals,
                    mean=np.mean(mont),
                    q05=np.quantile(mont, 0.05),
                    q95=np.quantile(mont, 0.95),
                )
            )
    diagnostic = []
    for n in [1, 2, 3, 4, 5, 8, 16, 32, 64]:
        for shift in [0.0, 0.5]:
            z, duration = scaled_table(n, shift=shift)
            on = np.abs(z).min(1) > 0.1
            diagnostic.append(
                dict(
                    intervals=n,
                    offset=shift,
                    visible=" ".join(map(str, np.flatnonzero(on))),
                    min_nonzero=abs(z[on]).min(),
                    max_off=abs(z[~on]).max() if (~on).any() else 0,
                )
            )
    write("scale", rows)
    write("salience", notes)
    write("scale_random", controls)
    write("phase", diagnostic)
    dump("timeline", examples)


if __name__ == "__main__":
    main()
