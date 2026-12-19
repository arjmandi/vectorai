"""Grade address records, then rederive every contrast from anonymous article sums."""

import sys
from functools import lru_cache

import numpy as np

from src.data import RESULTS, squad
from src.rowan import check
from src.rowan_data import DATA, digest
from src.sumac_data import HOME, table
from src.sumac_grade import anonymous, check_paid, covers, grade, measure
from src.sumac_pairs import SIZES, Panel, inventory
from src.tulip import save
from src.velocity_store import check_seals

from .common import score, write


def load(part, panel):
    path = HOME / (part + "_pairs.npz")
    (r,) = [t for t in table("sumac_pairs") if t["name"] == part]
    check(digest(path) == r["sha"] and int(r["n"]) == SIZES[part])
    with np.load(path) as a:
        check(np.array_equal(a["methods"], inventory(part)))
        check(np.array_equal(a["ask"], panel.ask) and np.array_equal(a["addr"], panel.addr))
        v = a["values"]
    check(v.shape == (len(inventory(part)), len(panel.ask), 3) and np.isfinite(v).all())
    left, right = v[:, :, 0], v[:, :, 1]
    check((left >= 0).all() and (right <= panel.lengths).all() and (left < right).all())
    check((right - left <= 30).all() and np.array_equal(v[:, :, :2], np.rint(v[:, :, :2])))
    return v


def evaluate(part):
    panel = Panel.load(part)
    v = load(part, panel)
    data = squad(part)
    q = panel.ask[::2]
    true = data.labels[q]
    check(np.array_equal(true, panel.addr[::2]) and np.all(true != panel.addr[1::2]))
    with np.load(DATA / (part + "_labels.npz")) as f:
        check(np.array_equal(data.labels, f["labels"]))
        bounds = f["bounds"][q]
    ptr = panel.memory.d.ptr[panel.addr]
    slots = panel.slots
    targets = []
    available = []
    for j, k in enumerate(q):
        row = slots[ptr[2 * j] : ptr[2 * j] + panel.lengths[2 * j]]
        ref = [tuple(a) for a in bounds[j] if a[0] >= 0]
        check(len(ref) == len(data.refs[k]) and np.all(np.diff(row[:, 0]) >= 0))
        check(all(0 <= u < w <= len(data.docs[true[j]]) for u, w in ref))
        targets.append(set(ref))
        available.append(covers(row, ref))

    @lru_cache(maxsize=131072)
    def mark(i, a, b):
        u, w = slots[ptr[i] + a, 0], slots[ptr[i] + b - 1, 1]
        qid, doc = panel.ask[i], panel.addr[i]
        check(0 <= u < w <= len(data.docs[doc]))
        exact = doc == true[i // 2] and (u, w) in targets[i // 2]
        return *score(data.docs[doc][u:w].strip(), data.refs[qid]), exact

    rows = measure(v, panel.addr, mark, np.array(available))
    mark.cache_clear()
    return anonymous(data.cluster[q], rows)


def replay(data, export):
    records, pairs = [], []
    check(set(data) == set(SIZES))
    for part in SIZES:
        rows, paired = grade(part, data[part])
        records.extend(rows)
        pairs.extend(paired)
    check_paid(records, table("hemlock_summary"))
    for name, rows in [("sumac_summary", records), ("sumac_paired", pairs)]:
        if export:
            write(name, rows)
        prior = table(name)
        check(len(prior) == len(rows))
        for a, b in zip(prior, rows, strict=True):
            check(set(a) == set(b))
            for k, s in a.items():
                if s != str(b[k]):
                    check(abs(float(s) - b[k]) < 1e-9)


def run(action):
    check(action in ("export", "replay", "verify"))
    check_seals(
        "SUMAC-CHECK-PLAN", "SUMAC-CHECK-CODE", "SUMAC-PAIRS", "SUMAC-GRADE-CODE", "HEMLOCK-SCORES"
    )
    path = RESULTS / "sumac_groups.npz"
    if action != "export":
        check_seals("SUMAC-GRADED")
    if action != "replay":
        data = {}
        for part in SIZES:
            data[part] = evaluate(part)
            print("graded", part, data[part].shape, flush=True)
        save(path, data)
    with np.load(path) as f:
        replay(dict(f), action == "export")
    print("verified", action, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
