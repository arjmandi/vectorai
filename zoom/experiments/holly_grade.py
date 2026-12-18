"""Grade only after all stored actions and both clock runs agree."""

import sys

import numpy as np

from src.acacia_grade import pack
from src.data import RESULTS
from src.guten import check
from src.holly_books import METHODS
from src.holly_grade import credit, paired, summary, verify
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .acacia_features import commit
from .acacia_fit import outcomes
from .acacia_inputs import books, offer, stem
from .holly_books import key, reopen


def file(part):
    return RESULTS / (key(part) + "books.npz")


def restore(part):
    from .guten_data import catalog

    with np.load(file(part)) as z:
        a = verify(dict(z))
    check(a["books"].tolist() == [int(t["book"]) for t in catalog(part)])
    return a


def pool(ordered):
    from .acacia_grade import restore as acacia
    from .acacia_report import history
    from .dogwood import restore as dogwood

    check_seals("ACACIA-TEST-GRADED", "DOGWOOD-TEST-GRADED")
    names, t = history(ordered)
    columns = [j for j, k in enumerate(names) if not k.endswith(".unprotected")]
    names = [names[j] for j in columns]
    check(len(names) == 23295)
    values = [t[:, columns]]
    for prefix, z, what in (
        ("acacia", acacia("test"), "methods"),
        ("dogwood", dogwood("test", "graded"), "readers"),
    ):
        check(np.array_equal(ordered, z["books"]))
        names.extend(prefix + "." + s for s in z[what].tolist())
        values.append(z["hit"].sum(1))
    scores = np.concatenate(values, axis=1)
    check(scores.shape == (60, len(names), 3) and len(names) == len(set(names)))
    return names, scores


def grade(part, act):
    from .guten_enroll import labels, targets

    refs = labels(part)
    records = []
    order = []
    ledger = table(stem(part))
    for j, ((meta, _, shelf, guard, questions), r) in enumerate(
        zip(books(part), table(key(part) + "placed"), strict=True)
    ):
        check(r["book"] == str(meta["book"]) and meta["input"] == r["input"])
        order.append(int(r["book"]))
        actions = reopen(part, r)
        _, truth, task = targets(meta, refs)
        items = []
        for i, slots in enumerate(questions):
            x = offer(shelf, guard, slots)
            check(x.fingerprint() == ledger[30 * j + i]["sha"])
            hit = outcomes(x, task.spans[i], truth[i].target)
            items.append(credit(x, actions[i], hit))
        records.append(pack(items))
        print(part, act, j + 1, r["book"], flush=True)
    data = verify(dict(books=np.array(order, "i"), names=np.array(METHODS), **pack(records)))
    check(act == "export" or file(part).exists())
    identity = save(file(part), data)
    restore(part)
    print(part, act, identity, flush=True)


def run(part, stage, act):
    check(act in ("export", "verify") and stage in ("grade", "report"))
    k = "HOLLY-BOOKS-" + part.upper()
    check_seals(
        "HOLLY-BOOKS-PLAN",
        "HOLLY-BOOKS-CORE",
        "HOLLY-BOOKS-CODE",
        k + "-PLACED",
        k + "-REPLAY",
        "HOLLY-GRADE-CORE",
        "HOLLY-GRADE-CODE",
        "ACACIA-" + part.upper() + "-INPUTS",
    )
    if part == "test":
        check_seals("HOLLY-GRADE-VAL-REPORT")
    if act == "verify" or stage == "report":
        check_seals("HOLLY-GRADE-" + part.upper() + "-GRADED")
    if stage == "grade":
        grade(part, act)
        return
    if act == "verify":
        check_seals("HOLLY-GRADE-" + part.upper() + "-REPORT")
    data = restore(part)
    rivals = pool(data["books"]) if part == "test" else None
    commit(key(part) + "scores", summary(data), act)
    commit(key(part) + "paired", paired(data, rivals), act)


if __name__ == "__main__":
    run(*sys.argv[1:])
