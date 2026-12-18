"""Reproduce the paired comparisons from the released counts only.

The historical portion of each joined matrix is an exact prefix. Verify the
anonymous counts against the earlier tables even on a platform with a different
ZIP compressor. Never open a private prediction, source page or checkpoint.
"""

import hashlib
import io
import sys

import numpy as np

from src.almond_pair import TESTED, paired, split
from src.almond_panel import READERS, WIDTH, confirm, display, labels, new_labels
from src.data import RESULTS
from src.fennel import NAMES
from src.guten import check
from src.sumac_data import table
from src.tarragon_stats import PANELS
from src.velocity_store import check_seals

from .common import write


def release(part):
    check_seals(
        "ALMOND-" + part.upper() + "-JOINT",
        "ALMOND-" + part.upper() + "-PRIOR",
        "ALMOND-PANEL-CORE",
        "ALMOND-PAIR-CODE",
        "ALMOND-PUBLIC-CODE",
    )
    stem = "almond_" + part + "_joint"
    with np.load(RESULTS / (stem + ".npz")) as f:
        data = dict(f)
    prior = labels(part)
    extra = new_labels(TESTED)
    full = {k: np.concatenate((prior[k], extra[k])) for k in prior}
    check(all(np.array_equal(v, data[k]) for k, v in full.items()))
    check(tuple(data["readers"]) == READERS)
    selected = [NAMES.index(table(display(r) + "_selection")[0]["primary"]) for r in READERS]
    check(np.array_equal(selected, data["selected"]))
    n = 4 + 2 * WIDTH + 3 * len(prior["names"])
    for k in PANELS[part]:
        prior[k] = np.ascontiguousarray(data[k][:, :n])
    confirm(prior, part, READERS[:2])
    fresh = split(data, prior, part)
    confirm({**fresh, **extra}, part, TESTED)
    return stem, prior, data, full, selected, n


def manifest(part, prior, n):
    old = table("almond_" + part + "_prior")[0]
    h = hashlib.sha256()
    for k, x in prior.items():
        a = np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("<"))
        h.update(f"{k}:{a.dtype.str}:{a.shape}:".encode())
        h.update(a.tobytes())
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **prior)
    matched = hashlib.sha256(buffer.getvalue()).hexdigest() == old["sha"]
    check(
        int(old["pages"]) == int(prior[part][:, 0].sum()) and len(prior[part]) == int(old["titles"])
    )
    return dict(
        part=part,
        rows=len(prior[part]),
        prefix=n,
        panels=len(PANELS[part]),
        direct=int(prior["direct"].sum()),
        sha=h.hexdigest(),
    ), matched


def run(action):
    check(action in ("export", "verify"))
    if action == "verify":
        check_seals("ALMOND-PUBLIC")
    rows = []
    for part in ("val", "eval"):
        stem, prior, data, full, selected, n = release(part)
        row, match = manifest(part, prior, n)
        if action == "export":
            check(match)
        rows.append(row)
        print(
            part, "original archive reproduced" if match else "checking portable hash", flush=True
        )
        results = []
        for k in PANELS[part]:
            results.extend(paired(data[k], prior[k], full, k, selected))
        check(table(stem) == [{k: str(v) for k, v in line.items()} for line in results])
        print(stem, len(results), flush=True)
    tag = "almond_public"
    if action == "export":
        write(tag, rows)
    check(table(tag) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", tag, action)


if __name__ == "__main__":
    run(*sys.argv[1:])
