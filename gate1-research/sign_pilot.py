"""One seen source with losslessly compressed angular signs."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from front_read import SHEET
from scope_sources import prepare
from sign_packet import GUIDES, decode, write
from sign_price import strip
from string_screen import small, source
from surface_fit import ROOT
from surface_grade import decoded

from common import save_json


def main():
    start = clock()
    torch.set_num_threads(1)
    tok, p, public, _, transitions = small()
    item = next(x for x in json.loads(SHEET.read_text())["rows"] if x["cap"] == 512)
    orig = source(item)
    full = strip(orig, 0)
    docs, meta = prepare(tok)
    i, v = item["i"], item["version"]
    doc = docs["dev"][i][v]
    if item["uid"] != meta["dev"][i]["uids"][v]:
        raise ValueError("Wrong pilot")
    dest = ROOT / "tmp" / "surface" / "sign-pilot"
    dest.mkdir(exist_ok=True, parents=True)
    records = []
    for width in (768, 512):
        for guide in GUIDES:
            t = clock()
            buf, debit = write(full, p, public, guide, width, 448)
            w = clock()
            path = dest / f"{width}-{guide}"
            path.write_bytes(buf)
            z, expanded, details = decode(path.read_bytes(), p, public, transitions)
            r = clock()
            if expanded != strip(orig, 8 * (len(orig) - len(expanded))) or len(buf) != 448:
                raise ValueError("Entropy stream mismatch")
            misses = np.flatnonzero(z != doc)
            err = None
            if len(misses):
                j = int(misses[0])
                err = dict(
                    j=j, truth=decoded(tok, doc[j : j + 1]), guess=decoded(tok, z[j : j + 1])
                )
            row = dict(
                guide=guide,
                setting=width,
                bytes=len(buf),
                expanded=len(expanded),
                debit=debit,
                sha256=hashlib.sha256(buf).hexdigest(),
                write_extra_s=w - t,
                read_s=r - w,
                correct=int((z == doc).sum()),
                first=err,
                at_67=decoded(tok, z[67:68]),
                details=details,
            )
            records.append(row)
            print(width, guide, row["expanded"], row["correct"], round(r - start, 1), flush=True)
    save_json(
        ROOT / "sign-pilot.json",
        dict(
            source=item["uid"],
            i=i,
            version=v,
            rows=records,
            common_write_s=sum(item["arms"]["checked"][k] for k in ("pre_s", "encode_s")),
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
