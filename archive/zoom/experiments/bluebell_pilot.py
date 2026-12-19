"""Verify the new decoder against full teacher forcing on training examples only."""

from time import perf_counter as clock

import numpy as np

from src.bluebell import ANSWERS, paths, prompts
from src.bluebell_device import Tree, batch
from src.guten import check
from src.hyacinth_device import encode, naive, run
from src.velocity_store import check_seals

from .common import write
from .freesia_probe import load
from .lilac_inputs import requests
from .magnolia_inputs import tokenizer


def panel(net, t, x, options):
    labels = tuple(encode(t, k) for k in ANSWERS)
    first = tuple(v[0] for v in labels)
    tree = Tree.make(labels[:options])
    pilot, _ = batch(net, x[:2], tree, first)
    start = clock()
    ordinary, charge = run(net, x, [labels[:options]] * len(x))
    plain = clock() - start
    start = clock()
    blocks = []
    logs = []
    for j in range(0, len(x), 12):
        data, info = batch(net, x[j : j + 12], tree, first, True)
        blocks.append(data)
        logs.append(info)
    diagnostic = clock() - start
    raw = np.concatenate([v["logp"] for v in blocks])
    field = np.concatenate([v["channels"] for v in blocks])
    truth = np.concatenate([v["exact"] for v in blocks])
    coarse = abs(field[:, :, 3] - truth)
    fine = abs(field[:, :, 4] - truth)
    error = abs(raw - ordinary)
    decisions = int((raw.argmax(1) != ordinary.argmax(1)).sum())
    subset = np.linspace(0, len(x) - 1, 8).astype(int)
    singles = np.stack([naive(net, x[i], tree.labels) for i in subset])
    direct = np.max(abs(singles - raw[subset]))
    check(error.max() < 0.002 and direct < 0.002 and np.max(abs(pilot["logp"] - raw[:2])) < 0.002)
    start = clock()
    for j in range(0, len(x), 12):
        data, info = batch(net, x[j : j + 12], tree, first, False)
        check(np.array_equal(data["logp"], raw[j : j + 12]))
    elapsed = clock() - start
    return dict(
        width=options,
        n=len(x),
        calls=charge["batches"],
        shortest=min(map(len, x)),
        longest=max(map(len, x)),
        inputs=sum(map(len, x)),
        outputs=len(x) * sum(map(len, tree.labels)),
        states=len(x) * len(tree.states),
        mean=error.mean(),
        worst=error.max(),
        decisions=decisions,
        singles=len(subset),
        direct=direct,
        last=max(v["gap"] for v in logs),
        coarse=coarse.mean(),
        worst_coarse=coarse.max(),
        fine=fine.mean(),
        worst_fine=fine.max(),
        plain=plain,
        diagnostic=diagnostic,
        elapsed=elapsed,
    )


def main():
    check_seals(
        "BLUEBELL-PLAN",
        "BLUEBELL-DEVICE-PLAN",
        "BLUEBELL-DEVICE",
        "BLUEBELL-PILOT-CODE",
        "BLUEBELL-VIEWS",
        "BLUEBELL-VIEWS-CODE",
        "MAGNOLIA-DEVICE",
        "FREESIA-PROBE-CODE",
        "HYACINTH-CODE",
    )
    t = tokenizer()
    rows = requests("train")
    net = load()
    result = []
    for count in (2, 3):
        x = []
        for j in np.linspace(0, len(rows) - 1, 12).astype(int):
            item = rows[j]
            for view in paths(item):
                table = prompts(item.question, view.bits)
                code = (j + view.limit) % count
                msg, labels = table[4 + (code % 3) if count == 2 else (j + view.limit) % 4]
                check(len(labels) == count)
                x.append(encode(t, msg))
        row = panel(net, t, sorted(x, key=len), count)
        print(row, flush=True)
        result.append(row)
    write("bluebell_pilot", result)


if __name__ == "__main__":
    main()
