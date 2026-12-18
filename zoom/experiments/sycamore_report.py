"""Replay all final comparisons from outcome counts indexed by book and policy."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import WIDTHS, check
from src.guten_windows import QUANTUM
from src.marigold_select import keys
from src.sumac_data import table
from src.sycamore_display import PLANS, UNSEEN
from src.sycamore_grade import flags, select
from src.sycamore_pair import distinct, panel
from src.tulip_grade import CHECKS, LABELS
from src.velocity_store import check_seals

from .common import write
from .sycamore_grade import restore
from .tulip_report import archive


def earlier(books):
    check_seals("TULIP-GRADED", "POPPY-GRADED", "MARIGOLD-GRADED")
    names, data, _ = archive(books)
    values = [data]
    for study in ("tulip", "poppy", "marigold"):
        with np.load(RESULTS / (study + "_test_books.npz")) as z:
            check(np.array_equal(z["books"], books))
            labels = z["names"].tolist()
            if study == "tulip":
                raw = z["totals"][..., 0]
            elif study == "poppy":
                j = z["metrics"].tolist().index("hit")
                raw = z["values"][..., j]
            else:
                labels = keys(labels)
                raw = z["bookscores"][..., 2].reshape(60, len(labels), 3)
            check(raw.shape == (60, len(labels), 3))
            values.append(raw)
            names.extend(study + "." + k for k in labels)
    data = np.concatenate(values, axis=1)
    check(len(names) == len(set(names)) == 22099)
    legal = np.array([not k.endswith(".unprotected") for k in names])
    check(legal.sum() == 22095 and np.array_equal(data[:, legal].sum(0).max(0), [728, 1088, 1259]))
    return names, data


def summary(split, source, chosen):
    labels = source["names"].tolist()
    masks = flags(labels)
    totals = source["totals"].sum(0)
    losses = source["losses"].sum(0)
    total = len(source["books"]) * 30
    rows = []
    for i, k in enumerate(labels):
        for j, w in enumerate(WIDTHS):
            block = dict(
                split=split,
                method=k,
                words_limit=w,
                n=total,
                chosen=int(k == chosen),
                direct=int(masks["direct"][i]),
                nested=int(masks["ordered"][i] or k == UNSEEN),
                full=int(masks["full"][i]),
                all_lost_words=losses[i, 0],
                requests_lost=losses[i, 1],
            )
            block.update(dict(zip(LABELS, totals[i, j], strict=True)))
            block.update(
                coverage=block["hit"] / total, expected=block["predicted"] / QUANTUM / total
            )
            rows.append(block)
    cert = source["certificates"]
    total_proof = cert.sum(0)
    total_proof[:, -1] = cert[:, :, -1].max(0)
    names = PLANS + (UNSEEN,) if split == "test" else PLANS
    checks = [
        dict(split=split, forecast=k, requests=total, **dict(zip(CHECKS, row, strict=True)))
        for k, row in zip(names, total_proof, strict=True)
    ]
    return rows, checks


def run(action):
    check(action in ("export", "verify", "audit", "pilot", "pilot_check"))
    check_seals(
        "SYCAMORE-DECISION-PLAN",
        "SYCAMORE-PAIR",
        "SYCAMORE-REPORT-CODE",
        "SYCAMORE-GRADE-CODE",
        "SYCAMORE-GRADE",
        "SYCAMORE-PILOT-GRADED",
    )
    if action == "audit":
        data = restore("pilot")
        rows, proof = summary("pilot", data, "")
        with np.load(RESULTS / "marigold_test_books.npz") as f:
            books = f["books"]
        names, old = earlier(books)
        print("verified", len(rows), len(proof), len(names), len(distinct(old)))
        return
    if action.startswith("pilot"):
        rows, proof = summary("pilot", restore("pilot"), "")
        items = {"pilot_summary": rows, "pilot_certificate": proof}
    else:
        check_seals("SYCAMORE-VAL-GRADED", "SYCAMORE-SELECTED", "SYCAMORE-TEST-GRADED")
        val = restore("val")
        choice = select(val["totals"][..., 0].sum(0))
        check([{k: str(v) for k, v in choice.items()}] == table("sycamore_choice"))
        test = restore("test")
        valrows, valproof = summary("val", val, choice["policy"])
        testrows, testproof = summary("test", test, choice["policy"])
        old, scores = earlier(test["books"])
        pairs = panel(test, old, scores, choice)
        for r in pairs:
            if r["primary"]:
                print(
                    r["level"],
                    r["methods"],
                    r["unique"],
                    r["mine"],
                    r["rival"],
                    r["delta"],
                    r["lo"],
                    r["hi"],
                )
        items = {"scores": valrows + testrows, "certificate": valproof + testproof, "paired": pairs}
    for k, data in items.items():
        name = "sycamore_" + k
        if action in ("pilot", "export"):
            write(name, data)
        check(table(name) == [{a: str(v) for a, v in r.items()} for r in data])
        print("verified", name, len(data))


if __name__ == "__main__":
    run(*sys.argv[1:])
