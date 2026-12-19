"""Materialize only unlabeled prompt and word coordinates. Keep tokenizer inputs private."""

import json
import sys
import time

import numpy as np
from tokenizers import Tokenizer

from src.folio_data import FOLDER
from src.orchid import HASH, HOME, STAGES, ensure, path, prompt, read_probe, signature
from src.velocity_store import check_seals

from .common import write
from .edit_build import file
from .edit_data import FIT
from .ladder_data import MAIN, NEW, ROOT, VALID
from .scidata import load
from .subview_data import parts


def articles(part):
    records = load(part)
    for begin in range(0, len(records), 12):
        with np.load(ROOT / f"source-{part}-{begin}.npz") as r:
            ids, choice, ptr = (r[k] for k in ("ids", "choice", "sent"))
        for j, item in enumerate(ids):
            i = j + begin
            data = records[i]
            ensure(data["id"] == str(item))
            title = data["title"]
            sentences = [data["sentences"][k] for k in choice[ptr[j] : ptr[j + 1]]]
            with np.load(file(part, i)) as d:
                ensure(str(d["id"].item()) == data["id"])
                width = int(d["width"])
                views = [d[f"mask{n}"] for n in range(3)]
            mask = np.unpackbits(np.vstack(views), axis=1, count=width).astype(bool)
            yield i, str(item), title, sentences, mask, list(map(len, views))


def run(stage):
    check_seals("EDIT_BUILD", "ORCHID-PLAN", "ORCHID-INPUT-CODE")
    HOME.mkdir(exist_ok=True, parents=True)
    file = FOLDER / "tokenizer.json"
    ensure(signature(file) == HASH)
    spec = json.loads(file.read_bytes())
    # Token names in a paper are literal words. Only the hand-supplied chat framing uses control IDs.
    spec["added_tokens"] = []
    tok = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
    tok.no_truncation()
    tok.no_padding()
    splits = dict(fit=FIT, dev=VALID, main=MAIN, transfer=[NEW[-1]], remaining=parts())
    if stage == "pilot":
        splits = {"pilot": FIT[:1]}
    now = time.perf_counter()
    ledger = []
    seen = set()
    for part in splits[stage]:
        for i, k, title, seq, mask, lens in articles(part):
            ensure(k not in seen)
            seen.add(k)
            v = prompt(tok, k, title, seq, mask)
            target = path(part, i)
            if stage != "pilot":
                if target.exists():
                    with np.load(target) as old:
                        ensure(
                            list(old.files) == list(v)
                            and all(np.array_equal(old[key], x) for key, x in v.items())
                        )
                else:
                    temp = target.with_suffix(".pending.npz")
                    np.savez(temp, **v)
                    temp.replace(target)
            r = dict(
                stage=stage,
                part=part,
                index=i,
                sentences=len(seq),
                selected=len(v["labels"]),
                prefix=len(v["prefix"]),
                new_tokens=len(v["tails"]),
                views=len(mask),
                short=lens[0],
                medium=lens[1],
                long=lens[2],
                sha=signature(target) if stage != "pilot" else "",
            )
            if stage != "pilot" and (len(ledger) % 25 == 0):
                read_probe(r)
            ledger.append(r)
            if i % 100 == 0 or stage == "pilot":
                print(
                    stage,
                    part,
                    i,
                    len(ledger),
                    r["prefix"],
                    r["selected"],
                    round(time.perf_counter() - now, 2),
                    flush=True,
                )
            if stage == "pilot" and len(ledger) == 3:
                return
    ensure(len(ledger) == STAGES[stage])
    write("orchid_inputs_" + stage, ledger)
    print(
        stage,
        len(ledger),
        sum(r["views"] for r in ledger),
        max(r["prefix"] for r in ledger),
        round(time.perf_counter() - now, 2),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
