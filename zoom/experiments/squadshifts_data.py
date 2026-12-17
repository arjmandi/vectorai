"""Reproduce the 36,419 new requests. Serving opens the separate unlabelled files only."""

import sys
import urllib.request
from hashlib import sha256

import orjson

from src.beacon import require
from src.data import squad
from src.squadshifts import (
    BASE_URL,
    COUNTS,
    HOME,
    PANELS,
    SOURCES,
    Request,
    mask,
    normalize,
    origin,
    prepare,
    verified,
)
from src.velocity_store import check_seals

from .common import write
from .reader_replay import compare, records
from .recovery_panels import PREVIOUS, read


def fetch():
    HOME.mkdir(exist_ok=True, parents=True)
    for name in PANELS:
        f = origin(name)
        if not f.exists():
            with urllib.request.urlopen(BASE_URL + f.name, timeout=60) as response:
                data = response.read()
            require(sha256(data).hexdigest() == SOURCES[name], "Unexpected download")
            with f.open("xb") as h:
                h.write(data)
        verified(name)
        print(name, SOURCES[name], flush=True)


def datasets():
    previous = set()
    known = set()

    def add(data):
        previous.update(normalize(s) for s in data.queries)
        known.update(normalize(s) for s in data.docs)

    for name in PREVIOUS:
        add(squad(name))
    for _, other in read():
        add(other)
    for name in PANELS:
        panel, summary = prepare(verified(name), previous, known, name == "reddit")
        request = mask(name, panel)
        row = dict(panel=name, source_sha=SOURCES[name], **summary)
        yield name, request, panel, row


def path(name):
    require(name in PANELS, "Wrong panel")
    return HOME / (name + "-request.json")


def requests(name):
    row = next(r for r in records("squadshifts_inputs") if r["panel"] == name)
    data = orjson.loads(path(name).read_bytes())
    require(set(data) == {"pages", "questions"}, "Unexpected observation")
    r = Request(**data)
    require(
        all(str(v) == row[k] for k, v in r.audit().items())
        and (len(r.questions), len(r.pages)) == COUNTS[name],
        "Different requests",
    )
    return r


def run(export):
    check_seals("SQUADSHIFTS-PLAN", "SQUADSHIFTS-INPUT-CODE")
    rows = []
    for name, r, _, row in datasets():
        if export:
            with path(name).open("xb") as f:
                f.write(orjson.dumps(r))
        rows.append(row)
        print(name, row["n"], row["documents"], row["groups"], row["prior"], flush=True)
    if export:
        write("squadshifts_inputs", rows)
    compare(records("squadshifts_inputs"), rows)
    for name in PANELS:
        requests(name)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["fetch"], ["verify"]), "Usage: [fetch|verify]")
    if sys.argv[1:] == ["fetch"]:
        fetch()
    else:
        run(len(sys.argv) == 1)
