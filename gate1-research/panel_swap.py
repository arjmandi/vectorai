"""Grader-only one-piece interventions on the unique textbook selector-only answer.

No source is passed to the packet reader. After reproducing the deployed
predictions, use a separate head on modified word streams solely for diagnosis.
"""

import argparse
import hashlib
import json
import lzma
import resource
from contextlib import nullcontext
from time import perf_counter as clock

import numpy as np
from panel_year import answers
from qa_copy_on_write import local_copies
from qa_data import ROOT, checked_model, cohorts
from qa_encode import qa_model
from qa_head import Reader, starts
from qa_isolate import worker
from qa_metrics import metrics
from qa_report import collect
from qa_run import names

from common import digest, save_json, verify

STEM = "qa-test-1280"


def packed(path, rows, requested):
    """The optional lossless local pack concatenates records in source and method order."""
    out = {}
    with lzma.open(path, "rb") as f:
        for i, r in enumerate(rows):
            for m, arm in sorted(r["outcomes"].items()):
                packet = f.read(r["cap"])
                if len(packet) != r["cap"] or hashlib.sha256(packet).hexdigest() != arm["sha256"]:
                    raise ValueError("Invalid archive member")
                if (i, m) in requested:
                    out[i, m] = packet
        if f.read(1) or set(out) != requested:
            raise ValueError("Wrong packet inventory")
    return out


def match(record, trace):
    if len(record) != len(trace) or any(
        t != {k: x[k] for k in t} for x, t in zip(record, trace, strict=True)
    ):
        raise ValueError("Registered trace changed")


def interventions(streams):
    for name in streams:
        orig = streams[name]
        for j in range(len(orig)):
            choices = {}
            for other, words in streams.items():
                if words[j] != orig[j]:
                    choices.setdefault(int(words[j]), []).append(other)
            for x, donors in choices.items():
                new = orig.copy()
                new[j] = x
                yield name, j, donors, new


def share_window(n, j, spans):
    return any(s <= j < s + 320 and s <= a < b <= s + 320 for a, b in spans for s in starts(n))


def run(archived, cow):
    start = clock()
    proof = ROOT / (STEM + "-audit.json")
    if json.loads(proof.read_text())["packets"] != 4862:
        raise ValueError("Incomplete panel")
    example = json.loads((ROOT / (STEM + "-examples.json")).read_text())["cases"]["direct"]
    i, j = example["i"], example["j"]
    rows = collect("test", 1280, packets=not archived)
    mismatches = []
    for k, item in enumerate(rows):
        f, s = (item["outcomes"][m]["trace"] for m in ("field", item["selected"]))
        mismatches.extend(
            (k, h)
            for h, (a, b) in enumerate(zip(f, s, strict=True))
            if a["verified"] != b["verified"]
        )
    if mismatches != [(i, j)]:
        raise ValueError("Expected one disagreement")
    rec = rows[i]
    tok = checked_model()
    doc = cohorts(tok, True)["test"][i]
    q = doc.question_rows[j]
    if doc.uid != rec["uid"] or q["qid"] != example["qid"]:
        raise ValueError("Source mismatch")
    prompts = [z["question"] for z in doc.question_rows]
    requested = {(i, "field"), (i, rec["selected"])}
    _, folder = names("test", i, 1280)
    if archived:
        packets = packed(ROOT / "tmp" / (STEM + ".packets.xz"), rows, requested)
    else:
        packets = {
            (k, m): verify(folder / m, rec["outcomes"][m]["sha256"]).read_bytes()
            for k, m in requested
        }
    streams = {}
    observations = {}
    with local_copies() if cow else nullcontext(), worker() as client:
        for arm in ("field", rec["selected"]):
            y = client.ask(packets[i, arm], prompts)
            r = rec["outcomes"][arm]
            ids = y["ids"].copy()
            info, trace = metrics(doc, tok, ids, y["positions"], True)
            if info["top1"] != r["top1"]:
                raise ValueError("Wrong number of piece errors")
            match(r["trace"], trace)
            streams[arm] = ids
            observations[arm] = dict(
                sha256=r["sha256"], read_s=float(y["read_s"]), peak=int(y["peak"])
            )
    streams["raw"] = doc.ids.copy()
    reader = Reader(qa_model(), None, tok)
    baseline = {}
    for arm, words in streams.items():
        trace = answers(reader, doc, prompts, words)
        if arm != "raw":
            match(rec["outcomes"][arm]["trace"], trace)
        baseline[arm] = dict(
            test=trace[j],
            all_verified=[t["verified"] for t in trace],
            errors=int((words != doc.ids).sum()),
        )
    result = []
    for arm, k, donors, new in interventions(streams):
        trace = answers(reader, doc, prompts, new)
        trial = trace[j]
        prev = baseline[arm]
        old = prev["test"]
        flags = np.array(prev["all_verified"])
        current = np.array([t["verified"] for t in trace])
        result.append(
            dict(
                arm=arm,
                position=k,
                donors=donors,
                was=tok.id_to_token(int(streams[arm][k])),
                now=tok.id_to_token(int(new[k])),
                shares_window=share_window(len(new), k, q["spans"]),
                range=trial["range"],
                located=trial["located"],
                verified=trial["verified"],
                delta=trial["verified"] - old["verified"],
                moved=int(trial["range"] != old["range"]),
                gained=np.flatnonzero(current > flags).tolist(),
                lost=np.flatnonzero(current < flags).tolist(),
            )
        )
        if len(result) % 10 == 0:
            print(len(result), round(clock() - start, 1), flush=True)
    save_json(
        ROOT / (STEM + "-swap.json"),
        dict(
            source=digest(proof),
            i=i,
            j=j,
            question=example["question"],
            qid=q["qid"],
            required=example["expected"],
            spans=q["spans"],
            observations=observations,
            baseline=baseline,
            rows=result,
            elapsed=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print("verified", len(result), sum(bool(x["delta"]) for x in result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    parser.add_argument("--cow", action="store_true")
    args = parser.parse_args()
    run(args.archived, args.cow)
