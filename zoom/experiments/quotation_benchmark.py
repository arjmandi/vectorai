"""Verify every committed action and reuse public fixed experiments across reader studies."""

import json
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import SIZE
from src.data import OUT
from src.verdict_policy import PANELS

from .common import write
from .observation_log import archive
from .reader_replay import compare, load, records


def path(stem):
    return OUT / (stem + "-fixed.json")


def certify(stem, spec, receipts, earlier):
    """First check every acquisition on every panel, then open the evaluation records."""
    from .verdict_grade import labels
    from .verdict_service import capture

    log = records(stem + "_actions")
    meta = records(stem + "_service")
    require(
        tuple(v["panel"] for v in meta) == tuple(PANELS)
        and len(log) == len(meta) * len(spec.current),
        "Wrong panel list",
    )
    observed = {}
    for row in meta:
        panel = row["panel"]
        y, raw, ids = capture(panel)
        actions = receipts(row, log, y, ids)
        require(tuple(actions) == spec.current, "Unsealed policy")
        observed[panel] = y, raw, actions
    print("verified all acquisitions", flush=True)
    stats = defaultdict(list)
    counts = []
    columns = {}
    denom = {}
    for panel in PANELS:
        y, raw, items = observed.pop(panel)
        book = labels(panel, y, raw)
        columns[panel] = {}
        denom[panel] = book.flags.sum(0).tolist()
        for key, a in items.items():
            row = book.score(a.act.mask, a.code)
            require(np.array_equal(a.act.billed, row["tokens"]), "Wrong bill")
            stats[key].extend(dict(panel=panel, method=key, **t) for t in book.by_article(row))
            levels = np.bincount(SIZE[a.act.mask], minlength=9)
            counts.append(
                dict(panel=panel, method=key, **{f"buy{j}": int(v) for j, v in enumerate(levels)})
            )
            if key in spec.static:
                columns[panel][key] = book.columns(row)
        print(panel, denom[panel], len(items), flush=True)
        del y, raw, items
    archive(stem, stats)
    write(stem + "_counts", counts)
    earlier_proof = json.loads(path(earlier).read_text())
    proofs = spec.solve(denom, columns, earlier_proof)
    path(stem).write_text(json.dumps(proofs, sort_keys=True, indent=2) + "\n")
    print("certified", len(proofs), "minimum costs", flush=True)


def results(stem, spec, earlier, export=False):
    data = spec.join(load(stem), load(earlier))
    proof = json.loads(path(stem).read_text())
    old = json.loads(path(earlier).read_text())
    tables = spec.audit(proof, old, data)
    tables["summary"] = list(
        spec.totals(data, records(stem + "_actions"), records(stem + "_counts"))
    )
    total = 0
    for dataset in (tables, None):
        if dataset is None:
            dataset = spec.report(data)
        for k, values in dataset.items():
            name = stem + "_" + k
            if export:
                write(name, values)
            total += compare(records(name), values)
    print(total, "verified public rows", flush=True)
