"""Isolated development comparison on 20 independently written 448-byte records per policy."""

import gc
import json
import resource
from time import perf_counter as clock

import numpy as np
from contrast_build import ARMS, SPEC, folder, read_spec, verify_packet
from hop_pilot import MODULES as HOP
from polarity_wire import marker
from public_worker import worker
from scope_grade import evaluate
from scope_questions import questions
from scope_sources import prepare
from sketch_run import targets
from surface_fit import ROOT, checked
from surface_grade import decoded

from common import digest, save_json, verify

MODULES = (
    *HOP,
    "contrast_plan",
    "contrast_planes",
    "contrast_frame",
    "contrast_wire",
    "scope_bind",
    "contrast_reader",
)
DEST = ROOT / "contrast-dev"


def filename(item):
    return DEST / (folder(item).name + ".json")


def verify_case(item, row, archived=False):
    for k in ("i", "version", "group", "target", "uid"):
        if row[k] != item[k]:
            raise ValueError("Source changed")
    if row["source"] != digest(SPEC) or set(row["outcomes"]) != set(ARMS):
        raise ValueError("Wrong set of methods")
    for key in ARMS:
        receipt = item["records"][key]
        x = row["outcomes"][key]
        if (
            receipt["sha256"] != x["sha256"]
            or len(x["binding"]) != 2
            or len(x["neural"]) != 2
            or x["n"] != 320
            or x["first_correct"] > x["covered"]
            or x["first_correct"] + x["plane_error"] != x["covered"]
            or x["covered"] + x["omitted"] != 320
            or not np.isfinite(x["sse"])
        ):
            raise ValueError("Invalid trial")
        if not archived:
            w = verify(folder(item) / key, receipt["sha256"]).read_bytes()
            verify_packet(w, receipt, key)


def coverage(doc, tok, out, bits):
    nb = out["assigned"]
    candidate = out["alternatives"]
    if (
        nb.shape != (320,)
        or int(nb.sum()) != bits
        or candidate.shape != (320, 4)
        or not np.isin(nb, [0, 1, 2]).all()
    ):
        raise ValueError("Wrong public schedule")
    live = np.arange(4)[None, :] < (1 << nb[:, None])
    chosen = out["first"]
    if not ((candidate == chosen[:, None]) & live).any(1).all():
        raise ValueError("Unsupported choice")
    hit = ((candidate == doc.ids[:, None]) & live).any(1)
    wrong = chosen != doc.ids
    bad = np.flatnonzero(hit & wrong)
    example = None
    if len(bad):
        j = int(bad[0])
        example = dict(
            j=j,
            bits=int(nb[j]),
            target=decoded(tok, doc.ids[j : j + 1]),
            read=decoded(tok, chosen[j : j + 1]),
        )
    return dict(
        covered=int(hit.sum()),
        omitted=int((~hit).sum()),
        plane_error=len(bad),
        crossed=example,
        distribution=np.bincount(nb, minlength=3).tolist(),
    )


def trial(item, doc, tok, h, info, negative, client):
    start = clock()
    row = {k: item[k] for k in ("i", "version", "target", "group", "uid")}
    if doc.uid != row["uid"]:
        raise ValueError("Mismatched question source")
    prompts = [z["question"] for z in doc.question_rows]
    scores = {}
    for key in ARMS:
        receipt = item["records"][key]
        buf = verify(folder(item) / key, receipt["sha256"]).read_bytes()
        verify_packet(buf, receipt, key)
        t = clock()
        pred = client.ask(buf, prompts)
        elapsed = clock() - t
        stats = coverage(doc, tok, pred, receipt["rate"]["extra"])
        scores[key] = dict(
            sha256=receipt["sha256"],
            wall_s=elapsed,
            peak=int(pred["peak"]),
            **stats,
            **evaluate(doc, tok, h, pred, info, negative),
            **{k: float(pred[k]) for k in ("read_s", "solve_s", "lex_s", "bind_s", "qa_s")},
        )
    row.update(
        outcomes=scores,
        source=digest(SPEC),
        seconds=clock() - start,
        grader_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    verify_case(item, row)
    return row


def main():
    start = clock()
    rows = read_spec()
    tok = checked()
    seen, metadata = prepare(tok)
    bank = marker(tok)
    matrices = targets(rows, seen)
    gc.collect()
    DEST.mkdir(exist_ok=True)
    with worker(MODULES, "contrast_reader") as c:
        for j, item in enumerate(rows, 1):
            path = filename(item)
            if path.exists():
                verify_case(item, json.loads(path.read_text()))
                continue
            i, v = item["i"], item["version"]
            raw = seen["dev"][i][v]
            info = metadata["dev"][i]
            doc = questions(tok, raw, info, v)
            row = trial(item, doc, tok, matrices[i, v], info, bank, c)
            save_json(path, row)
            print(j, len(rows), i, v, len(row["outcomes"]), round(clock() - start, 1), flush=True)


if __name__ == "__main__":
    main()
