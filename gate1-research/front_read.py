"""Isolated paired ablation, restricted to the five seen scope development sources."""

import hashlib
import json
import resource
from time import perf_counter as clock

from cavity_wire import tag
from front_records import DEST
from front_write import RATES, STYLES
from polarity_wire import marker
from public_worker import worker
from scope_grade import measure
from scope_questions import questions
from scope_sources import VERSIONS, prepare
from scope_trial import MODULES
from surface_fit import MODEL, ROOT, checked
from surface_public import context, embeddings, load
from turn_write import sq

from common import digest, save_json, verify

ARMS = {
    **{k: ("", "", k) for k in ("prior", "nominal", "direct", "exact")},
    **{
        k: ("omit", "full", k)
        for k in ("single", "frozen", "stack", "phase", "time", "long", "field")
    },
}
SHEET = ROOT / "front-records.json"
RECEIPTS = ROOT / "front-dev"


def folder(row):
    return DEST / f"{row['i']}-{row['version']}-{row['cap']}"


def packed(row, style, method):
    f = folder(row)
    src = verify(f / style, row["arms"][style]["sha256"]).read_bytes()
    buf = tag(src, ARMS[method], False)
    if len(buf) != row["cap"] or src[32:] != buf[32:]:
        raise ValueError("Invalid budget")
    return buf


def complete(sheet):
    if [(r["i"], r["version"], r["cap"]) for r in sheet] != [
        (i, v, c) for i in range(5) for v in VERSIONS for c in RATES
    ]:
        raise ValueError("Incorrect source list")
    for row in sheet:
        for style in STYLES:
            for method in ARMS:
                yield row, style, method


def filename(row):
    return RECEIPTS / (folder(row).name + ".json")


def audit(row, pin):
    a = json.loads(filename(row).read_text())
    if (a["i"], a["version"], a["cap"], a["proposals"]) != (
        row["i"],
        row["version"],
        row["cap"],
        pin,
    ):
        raise ValueError("Wrong result")
    for style in STYLES:
        for method in ARMS:
            o = a["outcomes"][style][method]
            w = verify(folder(row) / f"{style}-{method}", o["sha256"]).read_bytes()
            if w != packed(row, style, method) or o["n"] != row["n"] or len(o["binding"]) != 2:
                raise ValueError("Not a round trip")
        if set(a["outcomes"][style]) != set(ARMS):
            raise ValueError("Unexpected reader")
    return a


def main():
    start = clock()
    pin = digest(SHEET)
    sheet = json.loads(SHEET.read_text())["rows"]
    for row, style, method in complete(sheet):
        path = folder(row) / f"{style}-{method}"
        w = packed(row, style, method)
        if path.exists():
            if path.read_bytes() != w:
                raise ValueError("Different write")
        else:
            path.write_bytes(w)
    RECEIPTS.mkdir(exist_ok=True)
    tok = checked()
    model = load(MODEL)
    seen, metadata = prepare(tok)
    bank = marker(tok)
    with worker(MODULES, "scope_reader") as c:
        for j, row in enumerate(sheet, 1):
            t = clock()
            i, v, cap = row["i"], row["version"], row["cap"]
            path = filename(row)
            if path.exists():
                audit(row, pin)
                continue
            raw = seen["dev"][i][v]
            h = context(model, embeddings(model)[raw])
            if hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
                raise ValueError("Changed state target")
            info = metadata["dev"][i]
            doc = questions(tok, raw, info, v)
            if doc.uid != row["uid"]:
                raise ValueError("Wrong prompts")
            sides = {}
            for style in STYLES:
                outcomes = {}
                for method in ARMS:
                    fp = folder(row) / f"{style}-{method}"
                    b = fp.read_bytes()
                    claim = clock()
                    if b != packed(row, style, method):
                        raise ValueError("Receipt mismatch")
                    outcomes[method] = dict(
                        header_s=clock() - claim,
                        sha256=digest(fp),
                        **measure(doc, tok, h, info, bank, c, b),
                    )
                sides[style] = outcomes
            tmp = path.with_suffix(".json.part")
            save_json(
                tmp,
                dict(
                    i=i,
                    version=v,
                    group=info["group"],
                    cap=cap,
                    proposals=pin,
                    energy=sq(h),
                    outcomes=sides,
                    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    elapsed_s=clock() - t,
                ),
            )
            tmp.replace(path)
            audit(row, pin)
            print(j, len(sheet), i, v, cap, round(clock() - start, 1), flush=True)


if __name__ == "__main__":
    main()
