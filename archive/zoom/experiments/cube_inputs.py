"""Produce all ordered independent chat requests without publishing private text."""

import csv
import hashlib
import json
import sys
from collections import Counter

from src.cube_inputs import Case, job, pick, prepare
from src.data import RESULTS

from .common import write
from .hop_data import titles
from .turn_cache import code, tokenizer
from .turn_generate import BASE
from .turn_inputs import answers
from .volume_data import full, gold


def panel(phase):
    job(phase)
    truth = answers()
    names = {
        int(r["book"]): r["title"] for r in csv.DictReader((RESULTS / "hop_inventory.csv").open())
    }
    cases = []
    audit = []
    for b in [16] if phase == "pilot" else titles("test"):
        if b == 37:
            continue
        x, y = full(b), gold(b)
        for i, q in enumerate(x["questions"]):
            if y["hops"][i] != 4:
                continue
            assert y["missing"][i] == (truth[q] is None)
            rule, addr = pick([y["aligned"][k] for k in y["target"][i]], truth[q])
            if phase == "pilot" and len(cases) == 2 and rule == "admit":
                rule = "unused"
            audit.append(dict(book=b, index=i, status=rule))
            if rule == "admit":
                cases.append(Case(b, i, names[b], q, addr, tuple(x["docs"][p] for p in addr)))
    if phase == "test" and (len(audit) != 493 or len({c.book for c in cases}) != 19):
        raise ValueError("Check work list")
    return cases, audit


def inputs(phase):
    cases, audit = panel(phase)
    tok = tokenizer()
    rows, receipts = prepare(cases, lambda s: len(code(tok, s)))
    return audit, receipts, json.dumps(rows, ensure_ascii=False).encode()


def main(phase):
    audit, receipts, raw = inputs(phase)
    dest = BASE / (job(phase) + "-inputs.json")
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists() and dest.read_bytes() != raw:
        raise ValueError("A different set of requests exists")
    dest.write_bytes(raw)
    write(f"cube_{phase}_panel", audit)
    write(f"cube_{phase}_inputs", receipts)
    lengths = [x["tokens"] for x in receipts]
    print(
        phase,
        Counter(i["status"] for i in audit),
        len(lengths),
        sum(lengths),
        min(lengths),
        max(lengths),
    )
    print("prepared", job(phase), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1])
