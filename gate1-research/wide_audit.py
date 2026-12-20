"""A geometry intervention on all prior prefixes. Seen-data first-choice audit only."""

import hashlib
import json
import resource
from collections import Counter
from time import perf_counter as clock

import numpy as np
from contrast_build import CAP, folder, read_spec
from contrast_frame import evaluate
from contrast_run import filename, verify_case
from contrast_wire import parse
from relation_assets import shared
from scope_sources import prepare
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from wide_wire import restore, write

from common import save_csv, save_json, verify


def grade(frame, first, orig, x, tok):
    valid = np.arange(4)[None, :] < (1 << frame.order[:, None])
    hit = (valid & (frame.labels == x[:, None])).any(1)
    if not (valid & (frame.labels == first[:, None])).any(1).all():
        raise ValueError("Off shortlist")
    before = orig == x
    after = first == x
    case = None
    bad = np.flatnonzero(hit & ~after)
    if len(bad):
        j = bad[0]
        case = dict(
            j=int(j), truth=decoded(tok, x[j : j + 1]), guess=decoded(tok, first[j : j + 1])
        )
    return dict(
        n=len(x),
        covered=int(hit.sum()),
        before=int(before.sum()),
        after=int(after.sum()),
        fixed=int((after & ~before).sum()),
        broke=int((before & ~after).sum()),
        changed=int((orig != first).sum()),
        failed=len(bad),
    ), case


def main():
    start = clock()
    assets = shared()
    m, tok = assets[:2]
    m.requires_grad_(False)
    docs, _ = prepare(tok)
    records = []
    totals = {}
    for item in read_spec():
        r = json.loads(filename(item).read_text())
        verify_case(item, r)
        i, v = item["i"], item["version"]
        x = docs["dev"][i][v]
        h = context(m, embeddings(m)[x])
        if hashlib.sha256(h.tobytes()).hexdigest() != item["target"]:
            raise ValueError("Changed target")
        for arm, result in r["outcomes"].items():
            data = verify(folder(item) / arm, result["sha256"]).read_bytes()
            base, guide, depth, width, bits = parse(data)
            t = clock()
            buf = write(base, assets, guide, width, h)
            w = clock()
            first, frame = restore(buf, assets)
            end = clock()
            if depth != 2 or len(buf) != CAP:
                raise ValueError("Uncharged bits")
            orig, _, _ = evaluate(frame, payload=bits)
            counts, sample = grade(frame, first, orig, x, tok)
            if (
                counts["before"] != result["first_correct"]
                or counts["covered"] != result["covered"]
            ):
                raise ValueError("Inconsistent original packet")
            counts.update(write_extra_s=w - t, read_s=end - w)
            records.append(
                dict(
                    i=i,
                    version=v,
                    method=arm,
                    case=sample,
                    sha256=hashlib.sha256(buf).hexdigest(),
                    source=result["sha256"],
                    **counts,
                )
            )
            totals.setdefault(arm, Counter()).update(counts)
        print(i, v, len(records), round(clock() - start, 1), flush=True)
    save_csv(ROOT / "wide-summary.csv", [dict(method=k, **s) for k, s in sorted(totals.items())])
    save_json(
        ROOT / "wide-audit.json",
        dict(
            packets=len(records),
            cap=CAP,
            rows=records,
            seconds=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print(
        "verified", len(records), sum(r["fixed"] for r in records), sum(r["broke"] for r in records)
    )


if __name__ == "__main__":
    main()
