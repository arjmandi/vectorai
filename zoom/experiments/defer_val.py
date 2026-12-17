"""Choose on validation by indexing checked fixed prefix addresses only after the policy stops."""

import json
import sys

import numpy as np

from src.data import OUT, RESULTS
from src.defer import FAMILIES, acquire, fixed, menu
from src.guten import check, nested
from src.guten_acquire import Quote, Reader, scores, whole
from src.guten_inspect import full
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog
from .guten_forecast import load
from .guten_reveal import join
from .reader_replay import records
from .veto_views import arrays, save

FILE = OUT / "defer-val.npz"
MARKS = OUT / "defer-val-hits.npz"
CHOICE = OUT / "defer-choice.json"


def old_views(z, i, n):
    q = Quote.from_bank(z, i, n)
    p = q.problem("cap2")
    exact, reference = whole(p, Reader(z, i))
    terms = list(q.fallback())
    prefix = [full(terms, n)]
    for j in q.orders()[1]:
        terms[j] = exact[j]
        prefix.append(full(terms, n))
    check(prefix[-1].same(reference))
    return np.stack([t.x for t in prefix]), np.stack([t.gain for t in prefix])


def prepare(verify):
    check_seals(
        "GUTEN-VAL-FORECASTS", "GUTEN-ACQUIRE", "GUTEN-VAL-ORDERS", "GUTEN-INSPECTION-CHOICE"
    )
    from src.guten_acquire import EXACT

    known = arrays(OUT / "guten-val-orders.npz")
    groups = []
    for b, m in enumerate(catalog("val")):
        n = int(m["words"])
        z, info = load(m)
        check(info["book"]["sha"] == records("guten_val_forecasts")[b]["sha"])
        s, t = map(lambda k: scores(z, k), ("initial", "read"))
        x, u = map(np.stack, zip(*(old_views(z, i, n) for i in range(len(s))), strict=True))
        check(
            nested(x, n).all()
            and np.array_equal(known["starts"][b, :, EXACT.index("choose_cap2")], x[:, -1])
        )
        check(np.array_equal(known["gain"][b, :, EXACT.index("choose_cap2")], u[:, -1]))
        groups.append(
            dict(
                book=int(m["book"]),
                initial=s,
                reply=t,
                bill=z["reader_work"][:, :, 0],
                starts=x,
                gain=u,
            )
        )
        print("prepared", b + 1, m["book"])
    save(verify, FILE, join(groups))


def marks():
    from src.guten_acquire import EXACT

    from .guten_enroll import targets
    from .guten_grade import review
    from .guten_marks import labels

    check_seals("DEFER-VAL", "GUTEN-VAL-INSPECTION-HITS")
    data = arrays(FILE)
    known = arrays(OUT / "guten-val-inspection-hits.npz")["hits"][:, :, EXACT.index("choose_cap2")]
    group = labels("val")
    outcomes = []
    for b, m in enumerate(catalog("val")):
        shelf, reference, task = targets(m, group)
        z, _ = review(shelf, reference, task, data["starts"][b])
        check(np.array_equal(z["hits"][:, -1], known[b]))
        outcomes.append(z["hits"])
    save(False, MARKS, dict(hits=np.stack(outcomes)))


def priority(row):
    # If none qualify, put the best evidence count first.
    return (
        0 if row["pass_quality"] else 1,
        0 if row["pass_quality"] else -row["hits"],
        row["tokens"],
        -row["hits"],
        row["rounds"],
        row["minimum"],
        row["maximum"],
        row["step"],
    )


def select(data, h):
    s = data["initial"].reshape(-1, 32)
    t = data["reply"].reshape(-1, 32)
    cost = data["bill"].reshape(-1, 32)
    hits = h.reshape(len(s), 33, 3)
    check(s.shape == t.shape == cost.shape and len(s) == 480)
    ref = int(hits[:, -1].sum())
    check(ref == 707)

    def obs(i, j):
        return t[i, j]

    rows = []
    for p in [fixed(i) for i in range(33)] + menu():
        paid = acquire(p, s, obs)
        score = hits[np.arange(len(s)), paid.counts]
        good = int(score.sum())
        rows.append(
            dict(
                method=p.name,
                family=p.family,
                minimum=p.minimum,
                maximum=p.maximum,
                step=p.step,
                gap=p.step / 4,
                n=len(s),
                hits=good,
                short=int(score[:, 0].sum()),
                mid=int(score[:, 1].sum()),
                long=int(score[:, 2].sum()),
                ref=ref,
                pass_quality=int((ref - good) * 200 <= score.size),
                reads=int(paid.seen.sum()),
                tokens=int(cost[paid.seen].sum()),
                rounds=int(paid.turns.max(axis=1).sum()),
            )
        )
    winners = [min((r for r in rows if r["family"] == k), key=priority) for k in FAMILIES]
    winner = min(winners, key=priority)
    for r in rows:
        r.update(selected=int(r in winners), primary=int(r is winner))
    return rows, dict(choices=[r["method"] for r in winners], main=winner["method"])


def selection(verify):
    check_seals("DEFER-VAL", "DEFER-VAL-HITS")
    if verify:
        check_seals("DEFER-CHOICE")
    rows, result = select(arrays(FILE), arrays(MARKS)["hits"])
    if not verify:
        check(not (RESULTS / "defer_validation.csv").exists() and not CHOICE.exists())
        write("defer_validation", rows)
        with CHOICE.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    check(result == json.loads(CHOICE.read_text()))
    check(records("defer_validation") == [{k: str(v) for k, v in r.items()} for r in rows])
    print("verified", len(rows), result)


def choices():
    check_seals("DEFER-CHOICE")
    choice = json.loads(CHOICE.read_bytes())
    mapping = {p.name: p for p in menu()}
    return [mapping[k] for k in choice["choices"]], choice["main"]


def main(name):
    check_seals("DEFER-PLAN", "DEFER-CORE", "DEFER-VAL-CODE")
    if name in ("prepare", "rebuild"):
        prepare(name == "rebuild")
    elif name == "grade":
        marks()
    else:
        check(name in ("select", "verify"))
        selection(name == "verify")


if __name__ == "__main__":
    main(*sys.argv[1:])
