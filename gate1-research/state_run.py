"""Paired CPU heads over a single hard reconstruction of each development packet."""

import gc
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from front_read import SHEET, complete
from hop_pilot import MODULES as HOP
from polarity_wire import marker
from public_worker import worker
from scope_grade import evaluate
from scope_questions import questions
from scope_sources import prepare
from sketch_run import targets
from string_screen import source
from string_wire import tag
from surface_fit import CACHE, ROOT, checked

from common import digest, save_json, verify

MODULES = (
    *HOP,
    "inverse_vjp",
    "inverse_repair",
    "inverse_front",
    "scope_bind",
    "state_head",
    "state_reader",
)
ARMS = ("field", "single", "exact", "phase")
DEST = ROOT / "state-dev"
FOLDER = CACHE / "state-dev"


def paths(row):
    stem = f"{row['i']}-{row['version']}-{row['cap']}"
    return DEST / (stem + ".json"), FOLDER / stem


def wire(row):
    original = source(row)
    path, folder = paths(row)
    folder.mkdir(exist_ok=True, parents=True)
    records = {}
    for key in ARMS:
        b = tag(original, key, "valid")
        if len(b) != row["cap"] or b[32:] != original[32:]:
            raise ValueError("Wrong debit")
        dest = folder / key
        if dest.exists() and dest.read_bytes() != b:
            raise ValueError("Mismatched packet")
        dest.write_bytes(b)
        records[key] = digest(dest)
    return records


def verify_case(row, case, archive=False):
    for k in ("i", "version", "cap", "target", "uid", "center"):
        if row[k] != case[k]:
            raise ValueError("Wrong source")
    if case["sheet"] != digest(SHEET) or set(case["outcomes"]) != set(ARMS):
        raise ValueError("Wrong comparison")
    for key in ARMS:
        data = case["outcomes"][key]
        if not archive:
            w = verify(paths(row)[1] / key, data["sha256"]).read_bytes()
            if w != tag(source(row), key, "valid"):
                raise ValueError("Changed header")
        x, y = data["old"], data["new"]
        if x["n"] != 320 or y["n"] != 320 or x["sse"] != y["sse"] or not np.isfinite(x["sse"]):
            raise ValueError("Invalid lift")
        if x["first_correct"] != y["first_correct"] or data["after_sse"] > data["before_sse"]:
            raise ValueError("Unstable intervention")
        if data["accepted"]:
            if data["after_sse"] != 0 or data["before_sse"] == 0 or data["changed"] == 0:
                raise ValueError("Not a strict exact repair")
        elif data["changed"] or x != y:
            raise ValueError("Changed without accepted proposal")


def run(row, records, doc, info, tok, bank, h, client):
    if row["uid"] != doc.uid or hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
        raise ValueError("Identity mismatch")
    prompts = [q["question"] for q in doc.question_rows]
    out = {}
    for key in ARMS:
        t = clock()
        b = verify(paths(row)[1] / key, records[key]).read_bytes()
        z = client.ask(b, prompts)
        wall = clock() - t
        after = dict(
            y=z["y"],
            first=z["first"],
            ids=z["after"],
            positions=z["second_span"],
            model=z["second_qa"],
        )
        old = evaluate(doc, tok, h, z, info, bank)
        new = evaluate(doc, tok, h, after, info, bank)
        # Compare each result with the already recorded first-choice array, only after both responses.
        item = dict(
            sha256=records[key],
            old=old,
            new=new,
            wall_s=wall,
            old_disagreements=int((z["ids"] != z["first"]).sum()),
            new_disagreements=int((z["after"] != z["first"]).sum()),
            **{
                k: int(z[k]) for k in ("peak", "accepted", "changed", "calls", "trials", "backward")
            },
            **{
                k: float(z[k])
                for k in (
                    "solve_s",
                    "before_sse",
                    "after_sse",
                    "old_lex_s",
                    "new_lex_s",
                    "old_qa_s",
                    "new_qa_s",
                )
            },
        )
        out[key] = item
    return dict(
        **{k: row[k] for k in ("i", "version", "cap", "center", "target", "uid")},
        group=info["group"],
        outcomes=out,
        sheet=digest(SHEET),
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    start = clock()
    rows = json.loads(SHEET.read_text())["rows"]
    list(complete(rows))
    DEST.mkdir(exist_ok=True)
    # All headers are fixed before any prompt.
    paid = [wire(row) for row in rows]
    tok = checked()
    docs, meta = prepare(tok)
    bank = marker(tok)
    mats = targets([x for x in rows if x["cap"] == 448], docs)
    gc.collect()
    with worker(MODULES, "state_reader") as c:
        for j, (row, records) in enumerate(zip(rows, paid, strict=True), 1):
            path, _ = paths(row)
            if path.exists():
                verify_case(row, json.loads(path.read_text()))
                continue
            i, v = row["i"], row["version"]
            raw = docs["dev"][i][v]
            info = meta["dev"][i]
            doc = questions(tok, raw, info, v)
            case = run(row, records, doc, info, tok, bank, mats[i, v], c)
            verify_case(row, case)
            save_json(path, case)
            print(j, len(rows), i, v, row["cap"], round(clock() - start, 1), flush=True)


if __name__ == "__main__":
    main()
