"""Fresh service runs from the original documents, followed by independent response checks."""

import gc
import hashlib
import json
import sys
from time import perf_counter

import numpy as np
import torch

from src.data import RESULTS
from src.edge_data import DIR, inputs
from src.edge_reader import Reader
from src.occlusion import THRESHOLD
from src.occlusion_live import SERVICES, choose, deliver, memory, prepare, visible_bytes
from src.occlusion_scores import accounts, metrics

from .common import write
from .occlusion_grade import classifier
from .occlusion_panel import split_data
from .occlusion_write import checkpoint, part, where


def digest(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(x.tobytes())
    return h.hexdigest()


def output(job, method):
    return DIR / f"response-{job}-{method}.npz"


def service(job, method):
    if job not in ("pilot", "test") or method not in SERVICES:
        raise ValueError("Check workload")
    share = 1 if method == "full" else 0.5
    split = "dev" if job == "pilot" else job
    t = perf_counter()
    reader = Reader()
    estimator = cols = None
    if method != "full":
        weights = json.loads((RESULTS / "occlusion_models.json").read_text())
        estimator = classifier(method, weights)
        cols = weights[method]["columns"]
    a = perf_counter()
    docs = inputs(split)
    if job == "pilot":
        docs = docs[:6]
    b = perf_counter()
    book = prepare(reader, docs, method, limit=2 if job == "pilot" else None)
    c = perf_counter()
    buying, changes, forecast = choose(book, method, estimator, cols, share)
    d = perf_counter()
    ptr, keys, charges = deliver(reader, book, buying, changes)
    payload = ptr.astype("<i8", copy=False).tobytes() + keys.astype("<i4", copy=False).tobytes()
    e = perf_counter()
    location = memory([book.offsets, book.titles, book.sentences, book.eligible, book.membership])
    inventory = memory(book.inventory)
    candidate = 0
    p = book.proposals
    if p is not None:
        candidate = memory([p.ptr, p.keys, *p.columns.values(), *p.costs.values()])
        if book.rough is not None:
            candidate += book.rough.nbytes
    report = dict(
        method=method,
        articles=len(docs),
        questions=len(buying),
        eligible=int(book.eligible.sum()),
        calls=int(buying.sum()),
        load=a - t,
        source=b - a,
        prepare=c - b,
        plan=d - c,
        deliver=e - d,
        cold=e - t,
        warm=e - a,
        exact=float(charges[buying].sum()),
        emit=float(charges[~buying].sum()),
        **book.timing,
        visible=visible_bytes(book.blocks),
        location=location,
        inventory=inventory,
        features=candidate,
        bytes=len(payload),
        original=digest(*book.inventory),
        response=hashlib.sha256(payload).hexdigest(),
        output=len(keys),
        purchased=digest(buying),
    )
    result = dict(
        ptr=ptr,
        keys=keys,
        buy=buying,
        seconds=charges,
        titles=book.titles,
        sentences=book.sentences,
        initial=book.inventory[1],
        initial_ptr=book.inventory[0],
    )
    if book.proposals is not None:
        result.update(change=changes, probability=forecast)
        if book.rough is not None:
            result["head"] = book.rough
    np.savez_compressed(output(job, method), **result)
    return report


def reference(job):
    responses = []
    stop = 6 if job == "pilot" else 500
    for i in range(0, stop, 10):
        with np.load(part(where(job), i)) as f:
            ptr = f["p12"]
            keys, values = f["k12"], f["z12"]
            for a, b in zip(ptr[:-1], ptr[1:], strict=True):
                responses.append(keys[a:b][values[a:b] > THRESHOLD])
    return responses


def compare(job, inputs_to_check):
    panel, ref = split_data(job)
    expected = reference(job)
    if len(expected) != panel.size:
        raise ValueError("Missing complete reference")
    pairs = panel.costs["pairs"] > 0
    all_grade = []
    for method in inputs_to_check:
        with np.load(output(job, method)) as f:
            ptr = f["ptr"]
            keys = f["keys"]
            buy = f["buy"]
            flipped = f["change"] if method != "full" else np.zeros(len(panel.keys), bool)
            if not np.array_equal(f["sentences"], panel.costs["sentence"]) or not np.array_equal(
                f["titles"], panel.costs["article"]
            ):
                raise ValueError("Incompatible requests")
            if method == "full" and not np.array_equal(pairs, buy):
                raise ValueError("Full read omitted eligible request")
            report = accounts(panel, ref, flipped, buy)
            cells = np.zeros(panel.size, "i")
            for j, gold in enumerate(expected):
                ids = keys[ptr[j] : ptr[j + 1]]
                if (np.diff(ids) <= 0).any():
                    raise ValueError("Repeated claim")
                cells[j] = len(np.setxor1d(gold, ids, assume_unique=True))
                a, b = panel.ptr[j : j + 2]
                issued = panel.keys[a:b][(panel.raw[a:b] > THRESHOLD) != flipped[a:b]]
                if not np.array_equal(ids, gold if buy[j] else issued):
                    raise ValueError("Undeclared decision", j)
            if not np.array_equal(cells, report["errors"]):
                raise ArithmeticError("Incorrect flip ledger")
            if method == "depth0":
                head = f["head"]
                peak = float(np.abs(head - ref.margins[0]).max())
                changed = int(np.sum((head > THRESHOLD) != (ref.margins[0] > THRESHOLD)))
            else:
                peak = changed = 0
            call_difference = ""
            if job == "test" and method != "full":
                with np.load(RESULTS / "occlusion_test_choices.npz") as plans:
                    call_difference = int(np.sum(buy != plans[f"{method}_ratio_50"]))
            all_grade.append(
                dict(
                    method=method,
                    shifted_calls=call_difference,
                    discrepancy=peak,
                    crossed=changed,
                    **metrics(report),
                )
            )
    return all_grade


def run(job, methods=SERVICES):
    if job == "test":
        for key in ("OCCLUSION-PLAN", "OCCLUSION-READY", "OCCLUSION-TEST-RESULTS"):
            checkpoint(key)
    torch.set_num_threads(1)
    rng = np.random.default_rng(41378)
    order = rng.permutation(list(methods)).tolist()
    ledger = []
    for method in order:
        gc.collect()
        print("begin", method, flush=True)
        row = service(job, method)
        print(row, flush=True)
        ledger.append(row)
        (DIR / f"receipt-{job}-{method}.json").write_text(json.dumps(row) + "\n")
    checked = compare(job, order)
    if len({r["original"] for r in ledger}) != 1:
        raise ArithmeticError("Original claims differ")
    for row in checked:
        print(
            row["method"], row["f1"], row["recall"], row["discrepancy"], row["crossed"], flush=True
        )
    if set(order) == set(SERVICES):
        write(f"occlusion_{job}_live", ledger)
        write(f"occlusion_{job}_quality", checked)


if __name__ == "__main__":
    run(sys.argv[1], tuple(sys.argv[2:]) or SERVICES)
