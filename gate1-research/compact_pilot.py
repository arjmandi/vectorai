"""One known hard excerpt. Compare the same eight programs with a smaller header."""

import hashlib
import json
import resource
from time import perf_counter as clock

import torch
from compact_wire import decode, header, write
from front_read import SHEET
from refresh_fit import PROGRAMS, read_spec
from relation_assets import shared
from scope_sources import prepare
from sign_price import strip
from string_screen import source
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from text_constraint import alphabet
from turn_write import sq

from common import save_json


def main():
    start = clock()
    torch.set_num_threads(1)
    item = next(
        x
        for x in json.loads(SHEET.read_text())["rows"]
        if x["i"] == 2 and x["version"] == "original" and x["cap"] == 512
    )
    original = next(x for x in read_spec() if x["i"] == 2 and x["version"] == "original")
    angular = strip(source(item), 0)
    if original["input"] != hashlib.sha256(angular).hexdigest():
        raise ValueError("Measurement stream changed")
    m, tok, p, _, _, _, public = shared()
    m.requires_grad_(False)
    bank = alphabet(tok)
    docs, _ = prepare(tok)
    h = context(m, embeddings(m)[docs["dev"][2]["original"]])
    if hashlib.sha256(h.tobytes()).hexdigest() != item["target"]:
        raise ValueError("Target changed")
    dest = CACHE / "compact-pilot"
    dest.mkdir(exist_ok=True)
    records = []
    for g in PROGRAMS:
        t = clock()
        packet, debit = write(angular, p, public, g, 448)
        stop = clock()
        path = dest / g
        if path.exists() and path.read_bytes() != packet:
            raise ValueError("Previous record changed")
        path.write_bytes(packet)
        decoded = path.read_bytes()
        u = clock()
        labels, out, meta = decode(decoded, p, public, bank)
        loss = sq(context(m, embeddings(m)[labels]) - h)
        end = clock()
        if (
            header(decoded)[1:] != (g, None)
            or out[32:] != angular[32 : len(out)]
            or debit["extra"] != meta["extra"]
        ):
            raise ValueError("Nonreproducible compact measurement prefix")
        row = dict(
            method=g,
            sha256=hashlib.sha256(decoded).hexdigest(),
            expanded=hashlib.sha256(out).hexdigest(),
            cost=debit,
            decode=meta,
            earlier_signs=original["records"][g]["rate"]["signs"],
            earlier_sse=original["records"][g]["loss"],
            full=out == angular,
            sse=loss,
            encode_s=stop - t,
            read_s=end - u,
        )
        records.append(row)
        print(g, debit["signs"], round(loss, 5), out == angular, flush=True)
    save_json(
        ROOT / "compact-pilot.json",
        dict(
            i=2,
            version="original",
            cap=448,
            center=item["center"],
            pre_s=original["pre_s"],
            target=item["target"],
            input=original["input"],
            records=records,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
