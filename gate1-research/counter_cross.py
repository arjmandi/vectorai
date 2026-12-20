"""Cross two stored measurement plans and two readers after a date panel is complete.

Recompute full state and answer traces for the four combinations. Verify the
diagonal against the registered results and all four errors against the original
writer's complete menu. Never change which plan or lift it actually chose.
"""

import argparse
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from counter_angles import MODES, packet
from counter_data import split
from counter_reader import flat, tag
from counter_report import SIDES, collect
from counter_trial import MODULES, names
from drop_data import align
from public_worker import worker
from surface_fit import MODEL, ROOT, checked
from surface_public import context, embeddings, load
from turn_trial import compare

from common import digest, save_json


def switch(base, write, reader):
    buf = tag(base, reader, write["soft"])
    if flat(buf) != (reader, base) or buf[32:] != base[32:] or len(buf) != len(base):
        raise ValueError("Record changed outside the method and checksum")
    return buf


def sha(b):
    return hashlib.sha256(b).hexdigest()


def confirm(record, source, writer, reader):
    old = source["outcomes"][reader]
    opt = source["outcomes"][writer]["write"]
    slot = old["write"]["choices"][opt["index"]]
    if any(slot[k] != opt[k] for k in ("profile", "shift", "soft")):
        raise ValueError("Different plan in writer menu")
    if not np.isclose(record["sse"], slot["sse"], rtol=1e-6, atol=1e-8):
        raise ValueError("Crossed state error differs from the original fitted candidate")
    if writer == reader:
        keys = ("trace", "edits", "first_edits", "initial_correct", "top1", "verified", "sha256")
        if any(record[k] != old[k] for k in keys):
            raise ValueError("Registered read did not replay")


def score(tok, doc, h, row, pred, buf, sec):
    result = compare(doc, tok, h, pred)
    need = ("top1", "exact_string", "sse", "tokens", "initial_correct", "verified", "trace")
    r = {key: result[key] for key in need}
    for key, name in (("edits", "ids"), ("first_edits", "first")):
        r[key] = [int(pred[name][i] == doc.ids[i]) for i in row["positions"]]
    return dict(
        **r,
        sha256=sha(buf),
        state=sha(pred["y"].tobytes()),
        words=sha(pred["ids"].astype("<i4").tobytes()),
        peak=int(pred["peak"]),
        peak_mlx=int(pred["peak_mlx"]),
        wall_s=sec,
        **{k: float(pred[k]) for k in ("read_s", "solve_s", "qa_s", "lex_s")},
    )


def experiment(tok, model, client, row, docs, folder, receipt):
    payload = dict(i=row["i"], cap=row["cap"], source=digest(receipt), sides={})
    for side, raw in zip(SIDES, docs, strict=True):
        src = row["sides"][side]
        if src["uid"] != raw.uid:
            raise ValueError("Unaligned version")
        doc = align(tok, raw)
        prompts = [q["question"] for q in doc.question_rows]
        h = context(model, embeddings(model)[doc.ids])
        if sha(h.tobytes()) != src["target"]:
            raise ValueError("Context encoder changed")
        cases = {}
        for writer in MODES:
            base, ref = packet(row, folder, side, writer)
            for reader in MODES:
                buf = switch(base, ref["write"], reader)
                start = clock()
                pred = client.ask(buf, prompts)
                result = score(tok, doc, h, row, pred, buf, clock() - start)
                confirm(result, src, writer, reader)
                cases[f"{writer}_{reader}"] = result
        payload["sides"][side] = cases
    return payload


def validate(payload, row, folder, receipt):
    if (payload["i"], payload["cap"], payload["source"]) != (row["i"], row["cap"], digest(receipt)):
        raise ValueError("Source changed")
    for side in SIDES:
        readings = payload["sides"][side]
        if len(readings) != 4:
            raise ValueError("Missing or repeated arm")
        for writer in MODES:
            if folder is not None:
                base, ref = packet(row, folder, side, writer)
            for reader in MODES:
                rec = readings[f"{writer}_{reader}"]
                confirm(rec, row["sides"][side], writer, reader)
                if folder is not None and sha(switch(base, ref["write"], reader)) != rec["sha256"]:
                    raise ValueError("Changed measurements")
                if len(rec["trace"]) != row["questions"] or len(rec["edits"]) != len(
                    row["positions"]
                ):
                    raise ValueError("Missing observations")
                if sum(t["verified"] for t in rec["trace"]) != rec["verified"]:
                    raise ValueError("Changed answers")


def target(scope, cap, i):
    return ROOT / f"counter-{scope}-cross" / f"{i:02}-{cap}.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    name = f"counter-{scope}-{args.cap}"
    path = ROOT / f"{name}-audit.json"
    if json.loads(path.read_text())["packets"] != (40 if args.dev else 1360):
        raise ValueError("Run after a complete cap")
    rows = collect(args.cap, dev=args.dev)
    start = clock()
    tok = checked()
    docs = split(tok)[0][scope][: len(rows)]
    model = load(MODEL)
    records = []
    with worker(MODULES, "counter_reader") as c:
        for i, (row, pair) in enumerate(zip(rows, docs, strict=True)):
            receipt, folder = names(scope, i, args.cap)
            dest = target(scope, args.cap, i)
            if dest.exists():
                result = json.loads(dest.read_text())
                validate(result, row, folder, receipt)
            else:
                result = experiment(tok, model, c, row, pair, folder, receipt)
                validate(result, row, folder, receipt)
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_suffix(".json.part")
                save_json(part, result)
                part.replace(dest)
            records.append(dict(path=dest.name, sha256=digest(dest)))
            print(i + 1, len(rows), round(clock() - start, 1), flush=True)
    save_json(
        ROOT / f"{name}-cross-check.json",
        dict(
            source=digest(path),
            rows=records,
            seconds=clock() - start,
            grader_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
