"""Form comparable contextual records on the same development examples only."""

import hashlib
import json
import resource
from time import perf_counter as clock

from angular_wire import read
from front_read import SHEET
from relation_assets import shared
from relation_law import posterior
from scope_sources import prepare
from sketch_clash import once
from sketch_geometry import frame
from sketch_wire import MODES, prefix, write
from string_screen import source
from string_wire import tag
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from turn_write import sq

from common import digest, save_json

BITS = 64
CAP = 448
REFERENCE = ("single", "prior", "exact", "phase", "field")
RULES = ("linear", "rescore", "single", "frozen", "stack", "phase", "long", "field")
ARMS = tuple(
    [f"{family}_{rule}" for family in MODES for rule in RULES]
    + ["base_" + key for key in REFERENCE]
)
FOLDER = CACHE / "sketch"
SPEC = ROOT / "sketch-writes.json"


def name(i, version):
    return FOLDER / f"{i}-{version}"


def build(h, m, p, public, w):
    t0 = clock()
    base = prefix(w, BITS)
    pkt = read(base, p)
    q = posterior(pkt, p, public, "prior")[0]
    second = once(pkt, p, public)
    ax = frame(m, p["groups"][pkt["g"]], q, BITS, second)
    prep = clock() - t0
    out = {}
    for mode in MODES:
        for rule in RULES:
            t = clock()
            buf, rate = write(base, h, ax, mode, "clash_" + rule)
            out[mode + "_" + rule] = (buf, prep + clock() - t, rate)
    for rule in REFERENCE:
        t = clock()
        buf = tag(w, rule, "valid")
        out["base_" + rule] = (buf, clock() - t, None)
    return out


def budget(rate, cap):
    if (
        rate["header"] != 32
        or 8 * (cap - rate["header"] - rate["regions"]) != rate["angles"] + rate["contextual"]
        or rate["padding"]
        or rate["rounding"]
    ):
        raise ValueError("Uncharged storage")


def main():
    start = clock()
    m, tok, p, _, _, _, public = shared()
    m.requires_grad_(False)
    docs, meta = prepare(tok)
    cases = []
    for row in json.loads(SHEET.read_text())["rows"]:
        if row["cap"] != CAP:
            continue
        i, v = row["i"], row["version"]
        if row["uid"] != meta["dev"][i]["uids"][v]:
            raise ValueError("Wrong document")
        raw = docs["dev"][i][v]
        h = context(m, embeddings(m)[raw])
        if hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
            raise ValueError("Target drift")
        initial = source(row)
        base = row["arms"]["checked"]
        folder = name(i, v)
        folder.mkdir(parents=True, exist_ok=True)
        records = {}
        for arm, (buf, dt, rate) in build(h, m, p, public, initial).items():
            if len(buf) != CAP:
                raise ValueError("Changed length")
            if rate is None:
                r = base["rate"]
                rate = dict(
                    header=r["header"],
                    regions=r["regions"],
                    angles=r["signs"],
                    contextual=0,
                    padding=r["padding"],
                    rounding=r["rounding"],
                )
            budget(rate, CAP)
            path = folder / arm
            if path.exists() and path.read_bytes() != buf:
                raise ValueError("Non-reproducible packet")
            path.write_bytes(buf)
            records[arm] = dict(
                sha256=digest(path),
                rate=rate,
                extra_s=dt,
                write_s=dt + base["pre_s"] + base["encode_s"],
            )
        cases.append(
            dict(
                i=i,
                version=v,
                group=meta["dev"][i]["group"],
                target=row["target"],
                uid=row["uid"],
                center=row["center"],
                energy=sq(h),
                records=records,
            )
        )
        print(len(cases), i, v, len(records), round(clock() - start, 1), flush=True)
    save_json(
        SPEC,
        dict(
            cap=CAP,
            cases=cases,
            seconds=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
