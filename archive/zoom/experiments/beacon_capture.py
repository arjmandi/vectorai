"""Record the actual pre-read observations and every paid response in separate archives."""

import argparse
import json
from time import perf_counter

import mlx.core as mx
import numpy as np

from src import aperture
from src.beacon import full_fees, input_audit, observation, require
from src.beacon_record import PANELS, digest, old_coordinates, oldpath, store_observations
from src.data import CACHE, OUT, squad
from src.lens import Reader, answer, complete
from src.net import Net
from src.paid_spans import visible
from src.velocity_store import check_seals

from .common import write
from .recovery_panels import read, workload


def collect(reader, strings):
    """Only inference data enter this function. The full model uses the original batch order."""
    q, ids, score = reader.retrieve(strings, True)
    pointers, _ = aperture.predict(reader.head, q, reader.docs, ids)
    y = observation(visible(q, reader.docs, ids, score, pointers))
    positions = list(np.ndindex(ids.shape))
    work = [complete(q.ids(i), reader.docs.ids(ids[i, j]), ids[i, j], j) for i, j in positions]
    paid = answer(reader.model, work, 32).reshape(*ids.shape, 6)
    require(np.isfinite(paid).all() and np.all(paid[:, :, 0] == np.arange(8)), "Invalid source map")
    raw = np.empty((*ids.shape, 7), dtype=np.float64)
    raw[:, :, 2:5] = paid[:, :, 3:]
    raw[:, :, 5] = paid[:, :, 2] - paid[:, :, 1]
    raw[:, :, 6] = np.array([len(row[0]) for row in work]).reshape(ids.shape)
    require(np.array_equal(raw[:, :, 6], full_fees(y)), "Wrapped counts")
    for i, j in positions:
        doc = int(ids[i, j])
        span = paid[i, j, 1:3]
        require(np.array_equal(span.astype(int), span), "Non-integral interval")
        a, b = reader.docs.coordinates(doc, *span.astype(int))
        page = reader.pages[doc]
        while a < b and page[a].isspace():
            a += 1
        while a < b and page[b - 1].isspace():
            b -= 1
        require(0 <= a < b <= len(page), "Returned empty interval")
        raw[i, j, :2] = a, b
        a, b = int(y["starts"][i, j]), int(y["ends"][i, j])
        require(
            0 <= a < b <= len(page) and page[a:b].strip() == page[a:b],
            "Whitespace in cheap coordinates",
        )
    return y, raw, ids


def capture(panel, data, models):
    root = CACHE / ("recovery_live_" + panel + "_index_single")
    start = perf_counter()
    reader = Reader(root, *models, json.loads((OUT / "pointer_main.json").read_text()))
    require(data.docs == list(reader.pages), "Wrong sources")
    qs = workload(data)[: 128 if panel == "pilot" else 10_000]
    replies = []
    for lo in range(0, len(qs), 128):
        take = qs[lo : lo + 128]
        replies.append(collect(reader, [data.queries[int(i)] for i in take]))
        if lo % 512 == 0 or lo + len(take) == len(qs):
            mx.synchronize()
            print(
                panel,
                lo + len(take),
                round(perf_counter() - start, 3),
                mx.get_peak_memory(),
                flush=True,
            )
    mx.synchronize()
    finished = perf_counter()
    rows, pay, address = zip(*replies, strict=True)
    y = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    raw = np.concatenate(pay)
    ids = np.concatenate(address)
    original, coordinates = old_coordinates(panel, qs)
    audit = input_audit(y, ids, raw, original, coordinates)
    inventory = store_observations(panel, y, raw, ids, qs)
    report = dict(
        panel=panel,
        requests=len(qs),
        documents=len(data.docs),
        observations=ids.size,
        tokens=int(raw[:, :, 6].sum()),
        seconds=finished - start,
        **audit,
        **inventory,
        archive_sha=digest(oldpath(panel)),
        document_sha=digest(root / "index.vzm"),
        token_sha=digest(root / "tokens.npz"),
    )
    print("checked", panel, audit, flush=True)
    write("beacon_" + panel, [report])
    require(
        not any(audit[k] for k in ("addresses", "priority", "changed_0", "changed_8")),
        "Different complete or cheap reader, inspect before using",
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("pilot", "capture", "cpu"))
    action = parser.parse_args().job
    if action == "cpu":
        mx.set_default_device(mx.cpu)
        models = (
            Net("bge", mx.float32),
            Net("reader", mx.float32),
            aperture.Head("main", mx.float32),
        )
        root = CACHE / "recovery_live_pilot_index_single"
        reader = Reader(root, *models, json.loads((OUT / "pointer_main.json").read_text()))
        data = squad("check")
        obs, paid, ids = collect(reader, [data.queries[int(i)] for i in workload(data)[:3]])
        print("cpu", len(obs), paid.shape, ids.shape)
        return
    check_seals("BEACON-PLAN", "BEACON-CAPTURE-CODE", "RECOVERY-TIMES")
    models = Net("bge"), Net("reader"), aperture.Head("main")
    if action == "pilot":
        capture("pilot", squad("check"), models)
    else:
        check_seals("BEACON-PILOT")
        logs = [capture(k, panel, models) for k, panel in read()]
        require(tuple(row["panel"] for row in logs) == PANELS, "Missing collection")
        write("beacon_observations", logs)


if __name__ == "__main__":
    main()
