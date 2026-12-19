"""Score decisions after all receipts have been sealed. Rebuild public comparisons."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import SIZE
from src.data import OUT
from src.tilt_stats import audit, overview, proof, report
from src.tilt_trial import EXPANDED, MATCH, ORDER, SAME
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS

from .common import write
from .observation_log import archive
from .reader_replay import compare, load, records
from .tilt_service import restore
from .verdict_grade import CERTIFICATE as PRIOR
from .verdict_grade import labels
from .verdict_service import capture

CERTIFICATE = OUT / "tilt-fixed.json"


def verify():
    public = load("tilt")
    tables = audit(json.loads(CERTIFICATE.read_text()), json.loads(PRIOR.read_text()), public)
    tables.update(
        summary=list(
            overview(
                public, records("tilt_actions"), records("tilt_counts"), records("verdict_summary")
            )
        ),
        **report(public),
    )
    count = sum(compare(records("tilt_" + key), rows) for key, rows in tables.items())
    print(count, "verified public rows", flush=True)


def acquired(logs):
    meta = records("tilt_service")
    require(
        tuple(v["panel"] for v in meta) == tuple(PANELS) and len(logs) == len(meta) * len(ORDER),
        "Wrong panel list",
    )
    result = {}
    for row in meta:
        panel = row["panel"]
        y, raw, ids = capture(panel)
        acts = restore(row, logs, y, ids)
        result[panel] = y, raw, acts
    return result


def changes(panel, book, ops):
    a = ops[SAME]
    no = ops["same_start"]
    before = book.score(a.act.mask, a.code)
    after = book.score(no.act.mask, no.code)
    free = a.act.mask == 0
    require(np.array_equal(a.act.trace[~free], no.act.trace[~free]), "Changed path after starting")
    i = np.arange(book.n)
    for group, mask in {
        "all": np.ones(book.n, bool),
        "late": book.flags[:, 2],
        "hard": book.flags[:, 3],
        "missing": ~book.truth.any(1),
    }.items():
        for key in ("same_start", *MATCH[-4:]):
            b = ops[key]
            changed = (b.code != a.code) if key != "same_start" else free
            sel = changed & mask
            f = before["f1"][sel]
            hit = before["source"][sel]
            other = book.quality[i, b.code][sel]
            other_hit = book.truth[i, b.code][sel]
            yield dict(
                panel=panel,
                group=group,
                method=key,
                n=int(mask.sum()),
                affected=int(sel.sum()),
                entered=int(((a.act.mask > 0) & mask).sum()),
                reads=int(before["reads"][mask].sum()),
                must_pay=int(after["reads"][mask].sum()),
                old_f1=float(f.sum()),
                new_f1=float(other.sum()),
                old_source=int(hit.sum()),
                new_source=int(other_hit.sum()),
                better=int((other > f).sum()),
                worse=int((other < f).sum()),
            )


def main():
    check_seals(
        "TILT-PLAN",
        "TILT-DIAGNOSTIC",
        "TILT-SELECT",
        "TILT-SERVICE",
        "TILT-SERVICE-CODE",
        "TILT-GRADE-CODE",
        "VERDICT-GRADE",
        "VERDICT-GRADE-CODE",
        "BEACON-GRADE",
        "CROSSING-GRADE",
    )
    log = records("tilt_actions")
    ops = acquired(log)
    print("verified all acquisitions", flush=True)
    entries = defaultdict(list)
    counts = []
    columns = {}
    denom = {}
    detail = []
    for panel in PANELS:
        y, raw, acts = ops.pop(panel)
        book = labels(panel, y, raw)
        columns[panel] = {}
        denom[panel] = book.flags.sum(0).tolist()
        detail.extend(changes(panel, book, acts))
        for key, ans in acts.items():
            row = book.score(ans.act.mask, ans.code)
            require(np.array_equal(row["tokens"], ans.act.billed), "Mismatched bill")
            entries[key].extend(dict(panel=panel, method=key, **t) for t in book.by_article(row))
            levels = np.bincount(SIZE[ans.act.mask], minlength=9)
            counts.append(
                dict(panel=panel, method=key, **{f"buy{j}": int(v) for j, v in enumerate(levels)})
            )
            if key in EXPANDED:
                columns[panel][key] = book.columns(row)
        print(panel, denom[panel], len(acts), flush=True)
        del acts, raw, y
    data = archive("tilt", entries)
    del entries
    rows = list(overview(data, log, counts, records("verdict_summary")))
    write("tilt_counts", counts)
    write("tilt_summary", rows)
    write("tilt_changes", detail)
    docs = [proof(panel, denom, columns) for panel in COLLECTIONS]
    CERTIFICATE.write_text(json.dumps(docs, indent=2, sort_keys=True) + "\n")
    for key, items in audit(
        json.loads(CERTIFICATE.read_text()), json.loads(PRIOR.read_text()), data
    ).items():
        write("tilt_" + key, items)
    print("verified six expanded cost proofs", flush=True)
    for k, values in report(data).items():
        write("tilt_" + k, values)
        print(k, len(values), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "verify":
        verify()
    else:
        main()
