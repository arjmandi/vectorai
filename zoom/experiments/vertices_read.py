"""Materialize rankings from sealed packets, without task labels."""

import sys
import time
from dataclasses import asdict
from hashlib import sha256

import numpy as np

from src.edge_data import digest
from src.shelves_read import Reference
from src.vertex_controls import decode
from src.vertex_data import INPUT, N, earlier, load, ptr, questions, titles
from src.vertex_packet import restore
from src.vertex_study import (
    CHECKS,
    agreed,
    choose,
    folder,
    pack,
    read_book,
    read_csv,
    shared,
    verify,
)
from src.vertex_support import direct

from .bearings_lists import validate_order
from .common import write


def evaluate(blob, atlas, expected, query, group):
    # This is the deployment entry point. No original source arrays or
    # book-specific encoder belong to its input.
    if group == "residual":
        data, ptr = decode(blob, atlas, expected)
        return direct(query, data, ptr, False)
    model = restore(blob, atlas, expected)
    return model.evaluate(query)


def outcome(values):
    if values.ndim != 2 or values.shape[1] != 9 or values[:, 1].sum() <= 0:
        raise ValueError("Check score metrics")
    return dict(
        error=float(np.sqrt(values[:, 0].sum() / values[:, 1].sum())),
        overlap=float(values[:, 2].mean()),
        same=int(values[:, 5].sum()),
        certified=int(values[:, 8].sum()),
    )


def read_one(b, contract, agreement, a, other):
    seal = folder(b) / "sealed.json"
    if agreement["seal"] != digest(seal):
        raise ValueError("Changed source packet")
    manifest = read_book(b, contract)
    identity = bytes.fromhex(agreement["source"])
    q = load(b, "ask")
    n, g = len(q), manifest["groups"]
    out = {}
    checks = []
    # Only for evaluation. The original source vectors are absent from this call.
    with np.load(earlier(b), allow_pickle=False) as f:
        ref = f["scores"].astype(float) / N
    metric = Reference(ref)

    def store(key, x):
        if x.shape != (n, g) or key in out:
            raise ValueError("Bad score layout")
        order, values = metric.metrics(x)
        validate_order(order, n, g)
        out[key] = order.astype("<u2")
        out["metric_" + key] = values
        return outcome(values)

    store("reference", ref)
    # The half-precision reference is measured separately to avoid inflating
    # the storage comparison or using it to calibrate a query.
    h = direct(q, load(b), ptr(b), False)
    store("half", h.value)
    for row in manifest["records"]:
        key = row["key"]
        blob = pack(b, row["sha256"]).read_bytes()
        desc = other if row["group"] in ("vq", "residual") else a
        if row["shared"] != desc.key.hex() or sha256(blob).hexdigest() != row["sha256"]:
            raise ValueError("Changed record")
        start = time.perf_counter()
        ans = evaluate(blob, desc, identity, q, row["group"])
        seconds = time.perf_counter() - start
        result = store(key, ans.value)
        checks.append(
            dict(
                book=b,
                key=key,
                requests=n,
                groups=g,
                **result,
                opened=ans.opened,
                visits=ans.probes,
                seconds=seconds,
            )
        )
        del ans, blob
    from .shelves_read import controls

    choices = controls(b)
    np.testing.assert_array_equal(choices.pop("late"), out["reference"])
    for key, order in choices.items():
        validate_order(order, n, g)
        out[key] = order.astype("<u2")
    if set(k for k in out if not k.startswith("metric_")) != set(CHECKS) | {
        v.key for v in contract
    }:
        raise ValueError("Different numerical comparison")
    target = folder(b) / "orders.npz"
    tmp = target.with_suffix(".stage.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(target)
    with np.load(target, allow_pickle=False) as test:
        if set(test.files) != set(out):
            raise ValueError("Incomplete ranks")
        for key in out:
            np.testing.assert_array_equal(test[key], out[key])
    receipt = dict(
        book=b,
        requests=n,
        groups=g,
        source=agreement["source"],
        questions=digest(questions(b)),
        packets=digest(seal),
        baseline=digest(earlier(b)),
        alternative=digest(INPUT / f"scores-{b}.npz"),
        trained=digest(INPUT / f"pred-local-{b}.npz"),
        orders=digest(target),
    )
    return receipt, checks, {r.key: out["metric_" + r.key] for r in contract}


def main(split):
    verify("VERTICES-MENU.sha256", ("experiments/vertices_read.py",))
    verify(f"VERTICES-{split.upper()}_ASK.sha256")
    verify(f"VERTICES-{split.upper()}-READY.sha256", (f"results/vertices_{split}_seals.csv",))
    contract = agreed(split)
    locks = read_csv(split + "_seals")
    if tuple(int(x["book"]) for x in locks) != titles(split):
        raise ValueError("Incomplete book list")
    a, other, _ = shared()
    now = time.perf_counter()
    parts = []
    runs = []
    receipts = []
    for row in locks:
        b = int(row["book"])
        receipt, checks, measures = read_one(b, contract, row, a, other)
        receipts.append(receipt)
        runs.extend(checks)
        parts.append(measures)
        print(split, b, len(checks), round(time.perf_counter() - now, 3), flush=True)
    scores = {r.key: outcome(np.vstack([v[r.key] for v in parts])) for r in contract}
    write("vertices_" + split + "_checks", runs)
    write("vertices_" + split + "_ranks", receipts)
    write("vertices_" + split + "_scores", [dict(key=k, **v) for k, v in scores.items()])
    if split == "val":
        selections = choose(scores)
        write("vertices_choices", [asdict(r) for r in selections])
        for r in selections[:6]:
            print(r, flush=True)
    print("complete", split, len(scores), round(time.perf_counter() - now, 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
