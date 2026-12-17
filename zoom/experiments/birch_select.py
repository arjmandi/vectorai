"""Choose by the unpadded compute for a complete match on the validation books."""

import json
import sys

import numpy as np

from src.birch import BASE, METHODS, PUBLIC, SHAPES
from src.data import OUT, RESULTS
from src.guten import check
from src.sparse_budget import KINDS, POLICIES, Budget
from src.velocity_store import check_seals

from .birch_grade import path, views
from .common import write
from .defer_val import priority
from .reader_replay import records
from .veto_views import arrays

OUTPUT = OUT / "birch-choice.json"
REF = 707
REQUIRED = 700


def rank(row):
    return (
        *priority(dict(row, tokens=row["macs"])),
        METHODS.index(row["mode"]),
        KINDS.index(row["family"]),
    )


def budget(data, j):
    return Budget(*(data[k][:, j].reshape(-1, 32) for k in ("initial", "reply", "bill")))


def cost(b, raw, k):
    x = SHAPES[k].work(raw.reshape(-1, 32))
    y = np.take_along_axis(x, b.order, axis=1).cumsum(1, dtype="i8")
    return np.column_stack((np.zeros(len(y), "i8"), y))


def select(data, h):
    check(len(POLICIES) == 339 and h.shape == (16, len(METHODS), 30, 33, 3) and h.dtype == bool)
    rows = []
    picked = []
    for j, key in enumerate(METHODS):
        b = budget(data, j)
        work = cost(b, data["bill"][:, j], key)
        hits = h[:, j].reshape(-1, 33, 3)
        check(len(hits) == 480)
        for policy in POLICIES:
            k, r, c = b.trace(policy)
            found = hits[np.arange(len(k)), k]
            total = int(found.sum())
            a, m, longest = found.sum(0).tolist()
            rows.append(
                dict(
                    mode=key,
                    method=policy.name,
                    family=policy.family,
                    minimum=policy.minimum,
                    maximum=policy.maximum,
                    step=policy.step,
                    gap=policy.step / 4,
                    n=len(k),
                    short=a,
                    mid=m,
                    long=longest,
                    hits=total,
                    pass_quality=int(total >= REQUIRED),
                    reads=int(k.sum()),
                    rounds=int(r.sum()),
                    tokens=int(c.sum()),
                    macs=int(work[np.arange(len(k)), k].sum()),
                )
            )
        for t in KINDS:
            picked.append(
                min((row for row in rows if row["mode"] == key and row["family"] == t), key=rank)
            )
    one = [r for r in picked if r["mode"] != BASE]
    primary = min(one, key=rank)
    unrestricted = min(picked, key=rank)
    winners = {
        tag: min((r for r in one if r["mode"] in family), key=rank)
        for tag, family in (
            ("trajectory", [k for k in METHODS if k.startswith("dynamics")]),
            ("endpoint", [k for k in METHODS if k.startswith("plain")]),
            ("released", PUBLIC),
        )
    }
    check(len(one) == 48 and len(picked) == 52 and len(rows) == 4407)
    for row in rows:
        row.update(
            selected=int(row in picked),
            primary=int(row is primary),
            unrestricted=int(row is unrestricted),
        )
    out = dict(
        reference=REF,
        goal=REQUIRED,
        winners={k: [r["mode"], r["method"]] for k, r in winners.items()},
        choices={k: [r["method"] for r in picked if r["mode"] == k] for k in METHODS},
        primary=[primary["mode"], primary["method"]],
        unrestricted=[unrestricted["mode"], unrestricted["method"]],
    )
    return rows, out


def choices():
    check_seals("BIRCH-CHOICE", "BIRCH-SELECT-CODE")
    settings = json.loads(OUTPUT.read_bytes())
    check(settings["reference"] == REF and settings["goal"] == REQUIRED)
    return settings["choices"], tuple(settings["primary"])


def main(verify):
    check_seals(
        "BIRCH-VIEWS-PLAN",
        "BIRCH-SELECT-CODE",
        "BIRCH-VAL-HITS",
        "BIRCH-GRADE-CODE",
        "DEFER-CORE",
        "DEFER-VAL-CODE",
        "DEFER-VAL-HITS",
    )
    if verify:
        check_seals("BIRCH-CHOICE")
    key = "birch_validation"
    h = arrays(OUT / "defer-val-hits.npz")["hits"]
    check(h[:, :, -1].sum() == REF)
    rows, result = select(views("val"), arrays(path("val"))["hits"])
    if not verify:
        check(not (RESULTS / (key + ".csv")).exists() and not OUTPUT.exists())
        write(key, rows)
        with OUTPUT.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    check(result == json.loads(OUTPUT.read_bytes()))
    check(records(key) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", len(rows), result)


if __name__ == "__main__":
    check(sys.argv[1:] in (["select"], ["verify"]))
    main(sys.argv[1] == "verify")
