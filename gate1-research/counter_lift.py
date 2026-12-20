"""Cross the direction lift as a third factor on completed date inputs.

The original 2x2 replay contains the selected lift on each order. This command
performs all 272 complementary isolated reads. Together they enumerate every
combination of chosen schedule, probability law and hard or weighted direction.
"""

import argparse
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from counter_angles import packet
from counter_cross import MODES, SIDES, score, sha, target, validate
from counter_data import split
from counter_reader import flat, tag
from counter_report import collect
from counter_trial import MODULES, names
from drop_data import align
from public_worker import worker
from surface_fit import MODEL, ROOT, checked
from surface_public import context, embeddings, load

from common import digest, save_json, verify


def flip(base, plan, reader):
    w = tag(base, reader, not plan["soft"])
    name, newbase = flat(w)
    if (
        name != reader
        or w[32:] != base[32:]
        or tag(newbase, reader, plan["soft"]) != tag(base, reader, plan["soft"])
    ):
        raise ValueError("Lift was not the only change")
    return w


def validate_reading(x, side, writer, reader, other):
    used = side["outcomes"][writer]["write"]
    slot = used["index"] ^ 1
    alt = side["outcomes"][reader]["write"]["choices"][slot]
    if any(used[k] != alt[k] for k in ("profile", "shift")) or alt["soft"] == used["soft"]:
        raise ValueError("Measurement plan changed")
    if not np.isclose(x["sse"], alt["sse"], atol=1.0e-8, rtol=1.0e-6):
        raise ValueError("Different state cost")
    if x["initial_correct"] != other["initial_correct"] or x["first_edits"] != other["first_edits"]:
        raise ValueError("Changing the lift changed initial predictions")
    if len(x["trace"]) != len(other["trace"]) or x["tokens"] != other["tokens"]:
        raise ValueError("Denominator changed")


def inverse(tok, model, client, docs, row, cross, folder):
    payload = dict(i=row["i"], cap=row["cap"], sides={})
    for s, raw in zip(SIDES, docs, strict=True):
        doc = align(tok, raw)
        h = context(model, embeddings(model)[doc.ids])
        side = row["sides"][s]
        if sha(h.tobytes()) != side["target"] or raw.uid != side["uid"]:
            raise ValueError("Source changed")
        prompts = [q["question"] for q in doc.question_rows]
        arms = {}
        for writer in MODES:
            base, ref = packet(row, folder, s, writer)
            for reader in MODES:
                label = f"{writer}_{reader}"
                buf = flip(base, ref["write"], reader)
                start = clock()
                pred = client.ask(buf, prompts)
                x = score(tok, doc, h, row, pred, buf, clock() - start)
                validate_reading(x, side, writer, reader, cross["sides"][s][label])
                arms[label] = x
        payload["sides"][s] = arms
    return payload


def merge(row, cross, alt, folder):
    if (alt["i"], alt["cap"]) != (row["i"], row["cap"]):
        raise ValueError("Invalid trace")
    both = {}
    for s in SIDES:
        side = row["sides"][s]
        outcomes = {}
        for writer in MODES:
            w = side["outcomes"][writer]["write"]
            if folder is not None:
                base, _ = packet(row, folder, s, writer)
            for reader in MODES:
                name = f"{writer}_{reader}"
                present = cross["sides"][s][name]
                changed = alt["sides"][s][name]
                if (
                    folder is not None
                    and hashlib.sha256(flip(base, w, reader)).hexdigest() != changed["sha256"]
                ):
                    raise ValueError("Flip bytes changed")
                validate_reading(changed, side, writer, reader, present)
                for flag in (False, True):
                    label = name + ("_soft" if flag else "_hard")
                    outcomes[label] = present if flag == w["soft"] else changed
        both[s] = {**side, "outcomes": outcomes}
    return {**row, "sides": both}


def originals(scope, cap, archived=False):
    base = f"counter-{scope}-{cap}"
    pin = json.loads((ROOT / f"{base}-cross-check.json").read_text())
    verify(ROOT / f"{base}-audit.json", pin["source"])
    report = json.loads((ROOT / f"{base}-cross.json").read_text())
    if report["reads"] != (8 if scope == "dev" else 272):
        raise ValueError("Complete original crossings first")
    rows = collect(cap, archived=archived, dev=scope == "dev")
    for row, entry in zip(rows, pin["rows"], strict=True):
        i = row["i"]
        dest = target(scope, cap, i)
        if dest.name != entry["path"]:
            raise ValueError("Unaligned receipt")
        cross = json.loads(verify(dest, entry["sha256"]).read_text())
        receipt, folder = names(scope, i, cap)
        if archived:
            folder = None
        validate(cross, row, folder, receipt)
        yield row, cross, folder, entry["sha256"]


def path(scope, i, cap):
    return ROOT / f"counter-{scope}-lift" / f"{i:02}-{cap}.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    start = clock()
    prior = list(originals(scope, args.cap))
    tok = checked()
    docs = split(tok)[0][scope][: len(prior)]
    model = load(MODEL)
    records = []
    with worker(MODULES, "counter_reader") as c:
        for i, ((row, cross, folder, source), pair) in enumerate(zip(prior, docs, strict=True)):
            p = path(scope, i, args.cap)
            if p.exists():
                alt = json.loads(p.read_text())
                if alt["source"] != source:
                    raise ValueError("Unrelated trace")
                merge(row, cross, alt, folder)
            else:
                alt = inverse(tok, model, c, pair, row, cross, folder)
                alt["source"] = source
                merge(row, cross, alt, folder)
                p.parent.mkdir(parents=True, exist_ok=True)
                part = p.with_suffix(".json.part")
                save_json(part, alt)
                part.replace(p)
            records.append(dict(path=p.name, sha256=digest(p)))
            print(i + 1, len(prior), round(clock() - start, 1), flush=True)
    save_json(
        ROOT / f"counter-{scope}-{args.cap}-lift-check.json",
        dict(
            records=records,
            seconds=clock() - start,
            grader_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
