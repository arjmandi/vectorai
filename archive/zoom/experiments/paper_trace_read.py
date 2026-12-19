"""Place all nested paths first, with no reference panels open."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from src.data import CACHE, RESULTS
from src.paper_trace import FIL, METHODS, SIZE, check_picks, decide, emit, need, save, stamp
from src.velocity_store import check_seals

from .edit_build import available, file
from .edit_fit import ALL
from .edit_scores import cache, predictions
from .edit_select import SETTINGS, Proposal
from .ladder_audit import verify
from .ladder_data import NEW
from .scidata import load


def audit(paths):
    """Enforce an allowlist on reads of all experiment data during decision."""

    def block(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(CACHE) or path.is_relative_to(RESULTS):
            need(path in paths, "Unlisted file during placement", path)

    sys.addaudithook(block)


def run(action):
    need(action in ("export", "verify"))
    need(sys.flags.optimize == 0)
    check_seals("PAPER-TRACE-PLAN", "PAPER-TRACE-READ-CODE")
    verify()
    settings = json.loads(SETTINGS.read_text())
    need(
        settings["selected"]
        == dict(
            name="ensemble", weights=[0.8, 1, 1], free=False, add="difference.weighted", mix=0.75
        )
    )
    need(
        settings["direct"]
        == dict(
            name="ensemble", weights=[1, 1, 1], free=False, add="difference.endpoints", mix=0.25
        )
    )
    if action != "export":
        check_seals("PAPER-TRACE-READ")
    inputs = []
    for part, n in zip(NEW, SIZE, strict=True):
        inputs.append(
            [
                CACHE / f"sci-{part}.json",
                *(cache(part, name) for name in ALL),
                *(file(part, i) for i in range(n)),
            ]
        )
    allowed = {p for group in inputs for p in group}
    audit(allowed)
    digests, items, records, choices, stats = [], [], [], [], []
    for j in range(len(NEW)) if action == "export" else reversed(range(len(NEW))):
        part, n = NEW[j], SIZE[j]
        h = hashlib.sha256()
        for path in inputs[j]:
            h.update(path.name.encode() + b":" + hashlib.sha256(path.read_bytes()).digest())
        rows = load(part)
        need(len(rows) == n and all("targets" not in row for row in rows))
        preds = predictions(part)
        recs = list(available([part]))
        need(len(rows) == len(recs) == len(preds))
        out = {}
        for i in range(n) if action == "export" else reversed(range(n)):
            r = recs[i]
            name, bank = preds[i]
            need(name == r.identifier == rows[i]["id"] and i == r.i)
            out[i] = decide(Proposal.from_scores(r, bank), settings)
        digests.append(dict(part=part, n=n, files=len(inputs[j]), sha256=h.hexdigest()))
        items.append([stamp(row["id"]) for row in rows])
        records.append([row["bodyhash"] for row in rows])
        choices.append([out[i][0] for i in range(n)])
        stats.append([out[i][1] for i in range(n)])
        print(action, part, n, h.hexdigest()[:10], flush=True)
    # No experiment files are opened here until all placements are final.
    order = slice(None, None, 1 if action == "export" else -1)
    result = dict(
        methods=np.asarray(METHODS),
        part=np.repeat(np.arange(len(SIZE)), SIZE),
        item=np.concatenate(items[order]),
        record=np.concatenate(records[order]),
        pick=np.concatenate(choices[order]),
        check=np.concatenate(stats[order]),
    )
    mismatch = check_picks(result)
    print("dense disagreement", mismatch, "maxima", result["check"].max(axis=(0, 1)))
    # Allow only the two receipts, including verification reads.
    outputs = [FIL, RESULTS / "ladder_trace_inputs.csv"]
    allowed.update(outputs)
    save(FIL, result, action)
    emit("inputs", digests[order], action)


if __name__ == "__main__":
    run(*sys.argv[1:])
