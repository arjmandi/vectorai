"""Record only the offers, numeric confidence features and exact character positions."""

import io
import sys
from time import perf_counter

import orjson
import torch
import zstandard as zstd

from src.absence import HOME
from src.absence_decision import Offer, propose
from src.absence_field import Panel
from src.absence_model import HALTS

from .absence_basis import METHODS, lookup
from .absence_basis import restore as basis
from .absence_depth import restore as depth
from .absence_fit import OBJECTIVES
from .absence_fit import restore as fixed
from .absence_tokens import where
from .common import write
from .fact_encode import trained


def saved(mode, group, policy):
    return HOME / f"{mode}-{group}-{policy}.jsonl.zst"


def load(mode, group, policy):
    with io.BufferedReader(zstd.open(saved(mode, group, policy), "rb")) as source:
        return [Offer.load(orjson.loads(row)) for row in source]


def save(mode, group, policy, offers):
    dest = saved(mode, group, policy)
    tmp = dest.with_suffix(".temporary.zst")
    with zstd.open(tmp, "wb") as file:
        for answer in offers:
            file.write(orjson.dumps(answer.dump()) + b"\n")
    tmp.replace(dest)


@torch.inference_mode()
def emit(table, columns, predict, cap=4096):
    n = table.n
    results = {k: [None] * n for k in columns}
    seconds = tokens = 0
    start = perf_counter()
    for rows in table.plan(0, cap, False):
        ids, shape, role, idx = table.bundle(rows)
        tokens += ids.numel()
        mask = (shape >= 3).numpy()
        left, right = table.data["left"][idx], table.data["right"][idx]
        a = perf_counter()
        values = predict(ids, shape, role, rows)
        seconds += perf_counter() - a
        if set(columns) != set(values):
            raise ValueError("Unexpected branch")
        for label, y in values.items():
            items = propose(y.numpy(), mask, left, right)
            for i, v in zip(rows, items, strict=True):
                results[label][i] = v
    return results, dict(n=n, padded=tokens, compute=seconds, seconds=perf_counter() - start)


def split(mode, group, method, which=None):
    if mode == "closed":
        table = Panel.load(where(mode, group, "closed"))
    else:
        table = Panel.load(where(mode, group, "base" if method == "basis" else "joint"))
    stats = []

    def perform(columns, call, capacity=4096):
        result, details = emit(table, columns, call, capacity)
        for k, r in result.items():
            save(mode, group, k, r)
        details.update(mode=mode, split=group, method="+".join(columns))
        print(details, flush=True)
        stats.append(details)

    if mode == "closed":
        columns = ["previous", *(r + "_" + loss for loss in OBJECTIVES for r in ("flow", "local"))]
        for c in columns:
            if which and c != which:
                continue
            model = trained("flow64-4", 2, True) if c == "previous" else fixed(*c.split("_"))

            def call(ids, shape, role, rows, fn=model, goal=c):
                y = fn(ids, shape).permute(0, 2, 1, 3)
                return {goal: y[torch.arange(len(rows)), role]}

            perform((c,), call)
    elif method == "basis":
        q = lookup(mode, group)
        for rule in METHODS:
            c = "basis_" + rule
            writer = basis(mode, rule)

            def call(ids, shape, role, rows, fn=writer, goal=c):
                return {goal: fn(ids, shape, q[rows])}

            perform((c,), call)
    elif method == "depth":
        teacher = depth(mode)
        perform(HALTS, lambda ids, shape, role, rows: teacher(ids, shape), 3072)
    elif method == "frozen":
        reader = depth(None)

        def original(ids, shape, role, rows):
            visible = shape != 0
            x = reader.middle(reader.start(ids, shape), visible)
            return {"frozen": reader.answer("ends", x, visible)}

        perform(("frozen",), original, 4096)
    else:
        raise ValueError(method)
    write(f"absence_{mode}_{group}_{which or method}_emit", stats)


if __name__ == "__main__":
    torch.set_num_threads(2)
    method = sys.argv[1]
    if method == "closed":
        for job in ("check", "select", "test"):
            split(method, job, method, sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        for k in sys.argv[2:]:
            for job in ("check", "dev", "test"):
                split(int(k), job, method)
