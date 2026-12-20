"""Isolated paired reads. Grade only after all development packets are fixed."""

import gc
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from hop_pilot import MODULES as HOP
from polarity_wire import marker
from public_worker import worker
from scope_grade import evaluate
from scope_questions import questions
from scope_sources import VERSIONS, prepare
from sketch_build import ARMS, CAP, SPEC, budget, name
from surface_fit import MODEL, ROOT, checked
from surface_public import context, embeddings, load

from common import digest, save_json, verify

MODULES = (
    *HOP,
    "inverse_vjp",
    "sketch_geometry",
    "sketch_wire",
    "sketch_flow",
    "scope_bind",
    "sketch_reader",
)
DEST = ROOT / "sketch-dev"


def filename(item):
    return DEST / (name(item["i"], item["version"]).name + ".json")


def read_sheet():
    sheet = json.loads(SPEC.read_text())
    records = sheet["cases"]
    if sheet["cap"] != CAP or [(x["i"], x["version"]) for x in records] != [
        (i, v) for i in range(5) for v in VERSIONS
    ]:
        raise ValueError("Incomplete panel")
    return records


def verify_case(item, row, verify_wire=True):
    for k in ("i", "version", "group", "target", "uid"):
        if row[k] != item[k]:
            raise ValueError("Wrong result key")
    if row["source"] != digest(SPEC):
        raise ValueError("Wrong source artifact")
    if set(item["records"]) != set(ARMS) or set(row["outcomes"]) != set(ARMS):
        raise ValueError("Incomplete comparison")
    for arm in ARMS:
        receipt = item["records"][arm]
        stats = row["outcomes"][arm]
        budget(receipt["rate"], CAP)
        if (
            stats["sha256"] != receipt["sha256"]
            or len(stats["binding"]) != 2
            or len(stats["neural"]) != 2
        ):
            raise ValueError("Missing or mismatched score")
        if (
            verify_wire
            and verify(name(row["i"], row["version"]) / arm, stats["sha256"]).stat().st_size != CAP
        ):
            raise ValueError("Packet size changed")


def targets(rows, seen):
    m = load(MODEL)
    out = {}
    for row in rows:
        key = row["i"], row["version"]
        h = context(m, embeddings(m)[seen["dev"][key[0]][key[1]]])
        if hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
            raise ValueError("Encoding changed")
        out[key] = h
    return out


def evaluate_one(item, h, doc, tok, info, negative, client):
    t0 = clock()
    row = {k: item[k] for k in ("i", "version", "group", "target", "uid")}
    if row["uid"] != doc.uid:
        raise ValueError("Mismatched question source")
    prompts = [z["question"] for z in doc.question_rows]
    scores = {}
    for key in ARMS:
        receipt = item["records"][key]
        path = name(row["i"], row["version"]) / key
        buf = verify(path, receipt["sha256"]).read_bytes()
        if len(buf) != CAP:
            raise ValueError("Wrong cap")
        t = clock()
        pred = client.ask(buf, prompts)
        dt = clock() - t
        if not np.isfinite(pred["y"]).all():
            raise ValueError("Invalid lift")
        scores[key] = dict(
            sha256=receipt["sha256"],
            wall_s=dt,
            **evaluate(doc, tok, h, pred, info, negative),
            **{k: float(pred[k]) for k in ("read_s", "solve_s", "lex_s", "bind_s", "qa_s")},
            **{k: int(pred[k]) for k in ("calls", "backward", "feasible", "peak")},
        )
    row.update(
        outcomes=scores,
        source=digest(SPEC),
        seconds=clock() - t0,
        grader_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    verify_case(item, row)
    return row


def main():
    start = clock()
    rows = read_sheet()
    tok = checked()
    seen, metadata = prepare(tok)
    bank = marker(tok)
    matrices = targets(rows, seen)
    gc.collect()
    DEST.mkdir(exist_ok=True)
    with worker(MODULES, "sketch_reader") as c:
        for j, item in enumerate(rows, 1):
            path = filename(item)
            if path.exists():
                verify_case(item, json.loads(path.read_text()))
                continue
            i, v = item["i"], item["version"]
            raw = seen["dev"][i][v]
            info = metadata["dev"][i]
            doc = questions(tok, raw, info, v)
            row = evaluate_one(item, matrices[i, v], doc, tok, info, bank, c)
            tmp = path.with_suffix(".json.part")
            save_json(tmp, row)
            tmp.replace(path)
            print(j, len(rows), i, v, len(row["outcomes"]), round(clock() - start, 1), flush=True)


if __name__ == "__main__":
    main()
