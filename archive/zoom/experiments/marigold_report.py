"""Anonymous receipt replay of five models, nine interval scores and 451 placement policies."""

import csv
import sys

import numpy as np

from src.data import RESULTS
from src.dill_grade import MODES
from src.guten import WIDTHS, check
from src.marigold import CONDITIONS
from src.marigold_focus import OPTIONS
from src.marigold_grade import FEATURES
from src.marigold_report import Panel, compare
from src.marigold_select import SHAPE, TARGETS, keys, option_sets, pick
from src.salvia import DETAIL
from src.velocity_store import check_seals

from .common import write
from .marigold_grade import replay
from .tulip_report import archive


def previous(books):
    with np.load(RESULTS / "dill_books.npz") as f:
        check(np.array_equal(books, f["books"]) and list(MODES) == f["modes"].tolist())
        names = [a + "_" + k for a in f["names"].tolist() for k in MODES[:-1]]
        counts = f["scores"][:, :, :, :-1].transpose(0, 1, 3, 2, 4).reshape(60, -1, 3, 2)
        literal = Panel(names, counts, (0, 1)).audit()
    with np.load(RESULTS / "salvia_books.npz") as f:
        check(np.array_equal(books, f["books"]))
        limit = len(f["names"]) - len(DETAIL) + 1
        check(f["names"][limit - 1] == "control_blank")
        generated = Panel(
            f["names"][:limit].tolist(), f["counts"][:, :limit][:, :, :, [0, 5]], (0, 1)
        ).audit()
    names, scores, _ = archive(books)
    with np.load(RESULTS / "tulip_test_books.npz") as f:
        check(np.array_equal(books, f["books"]) and len(names) == 815)
        names += ["tulip." + k for k in f["names"].tolist()]
        scores = np.concatenate([scores, f["totals"][..., 0]], axis=1)
    evidence = Panel(names, scores[..., None], (2,)).audit()
    check(len(names) == 1032 and sum(k.endswith(".unprotected") for k in names) == 4)
    check(
        np.array_equal(
            scores.sum(0)[[not t.endswith(".unprotected") for t in names]].max(0), [727, 1085, 1259]
        )
    )
    return literal, generated, evidence


def detailed(t, chosen):
    labels = t["names"].tolist()
    names = keys(labels)
    flags = option_sets(labels)
    totals = t["sum"].reshape(-1, 3, len(FEATURES))
    rows = []
    for r in chosen:
        idx = int(r["index"])
        check(names[idx] == r["name"] and flags["ordered"][idx] and not flags["paid"][idx])
        for h, w in enumerate(WIDTHS):
            rows.append(
                dict(
                    group=r["group"],
                    index=idx,
                    name=names[idx],
                    width=w,
                    n=1800,
                    **dict(zip(FEATURES, totals[idx, h], strict=True)),
                )
            )
    front = []
    for i, model in enumerate(CONDITIONS):
        for j, score in enumerate(OPTIONS):
            for level in ("all", "ordered"):
                valid = (flags["method"] == i) & (flags["form"] == j)
                if level == "ordered":
                    valid &= flags["ordered"] & ~flags["paid"]
                ids = np.flatnonzero(valid)
                for d, tag in enumerate(TARGETS):
                    for h, w in enumerate((*WIDTHS, "mean")):
                        x = totals[ids, :, d]
                        k = ids[np.argmax(x.mean(1) if h == 3 else x[:, h])]
                        v = totals[k].mean(0) if h == 3 else totals[k, h]
                        front.append(
                            dict(
                                condition=model,
                                objective=score,
                                group=level,
                                target=tag,
                                n=1800,
                                width=w,
                                candidates=len(ids),
                                leader=names[k],
                                **dict(zip(FEATURES, v, strict=True)),
                            )
                        )
    return rows, front


def cross(t, split):
    rows = []
    for i, b in enumerate(t["books"]):
        scores = {
            f"best_{m}_{h}": v
            for h, x in zip(WIDTHS, t["upper"][i], strict=True)
            for m, v in zip(TARGETS[:2], x, strict=True)
        }
        rows.append(
            dict(
                split=split,
                book=b,
                n=30,
                **dict(zip(t["counts"].tolist(), t["coverage"][i], strict=True)),
                **scores,
            )
        )
    return rows


def agreement(t):
    x = t["bookscores"]
    rows = []
    for k, family in enumerate(CONDITIONS):
        for j, name in enumerate(OPTIONS[:3]):
            delta = x[:, k, j] - x[:, k, j + 3]
            check(delta.shape == (60, SHAPE[2], 3, 3))
            for z, target in enumerate(TARGETS):
                v = delta[..., z]
                for h, w in enumerate(WIDTHS):
                    d = v[:, :, h]
                    rows.append(
                        dict(
                            model=family,
                            objective=name,
                            metric=target,
                            width=w,
                            methods=d.shape[1],
                            books=len(d),
                            changed=int((abs(d) > 1e-10).sum()),
                            maximum=float(np.max(abs(d))),
                            worst=float(np.max(abs(d.sum(0)))) / 18,
                        )
                    )
    return rows


def report(action):
    check(action in ("export", "replay"))
    check_seals(
        "MARIGOLD-CORE",
        "MARIGOLD-SELECTED",
        "MARIGOLD-GRADED",
        "MARIGOLD-GRADE-CODE",
        "MARIGOLD-FOCUS",
        "MARIGOLD-REPORT-CODE",
        "MARIGOLD-DECISION-PLAN",
        "DILL-BOOKS",
        "SALVIA-BOOKS",
        "TULIP-SELECTED",
        "TULIP-GRADED",
        "TULIP-REPORT-CODE",
    )
    if action == "replay":
        check_seals("MARIGOLD-RESULTS")
    development = replay("val")
    chosen = pick(development["bookscores"], development["names"].tolist())
    test = replay("test")
    check(np.array_equal(test["names"], development["names"]))
    controls = previous(test["books"])
    r, f = detailed(test, chosen)
    c = cross(development, "val") + cross(test, "test")
    b = agreement(test)
    print("assembled", len(r), len(f), len(c), len(b), [len(k.names) for k in controls], flush=True)
    paired = compare(test, chosen, *controls)
    for k, rows in zip(
        ("summary", "front", "supply", "identity", "paired"), (r, f, c, b, paired), strict=True
    ):
        tag = "marigold_" + k
        path = RESULTS / (tag + ".csv")
        if action == "export":
            check(not path.exists())
            write(tag, rows)
        with path.open() as stream:
            for a, x in zip(rows, csv.DictReader(stream), strict=True):
                check(a.keys() == x.keys())
                for key, v in a.items():
                    if isinstance(v, float):
                        check(abs(v - float(x[key])) < 1e-8)
                    else:
                        check(str(v) == x[key])
    print("verified", action, chosen[4]["name"], len(paired))


if __name__ == "__main__":
    report(sys.argv[1])
