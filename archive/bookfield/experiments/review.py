"""Show distinct responses in random order without method labels. Join the recorded model review."""

import csv
import random

from .common import BOOKS, DATA, labels, read, write


def response_table():
    rows = read("qa_detail")
    rng = random.Random(236)
    groups = []
    for b in BOOKS:
        for i, x in enumerate(labels(b), start=1):
            answers = sorted(
                set(r["generated"] for r in rows if r["book"] == b and int(r["id"]) == i)
                - {"UNKNOWN"}
            )
            rng.shuffle(answers)
            groups.append((b, i, x["question"], x["reference"], answers))
    return groups


def show():
    for b, i, _q, ref, answers in response_table():
        print(f"{b[0]}{i} {ref} | " + " / ".join(f"{j + 1} {a}" for j, a in enumerate(answers)))


def score():
    from .integrity import verify

    verify("qa")
    with (DATA / "review.tsv").open() as f:
        keep = {
            (r["book"], int(r["id"])): set(int(j) for j in r["accepted"].split())
            for r in csv.DictReader(f, delimiter="\t")
        }
    catalog = []
    assert len(keep) == 72
    for b, i, q, ref, answers in response_table():
        ids = keep[(b, i)]
        assert all(1 <= n <= len(answers) for n in ids), (b, i, ids)
        for n, a in enumerate(answers, start=1):
            catalog.append(
                dict(
                    book=b,
                    id=i,
                    question=q,
                    reference=ref,
                    response=n,
                    answer=a,
                    accepted=int(n in ids),
                )
            )
    write("review", catalog)
    ok = {(r["book"], r["id"], r["answer"]) for r in catalog if r["accepted"]}
    summary = []
    raw = read("qa_detail")
    for r in raw:
        r["accepted"] = int((r["book"], int(r["id"]), r["generated"]) in ok)
    write("qa_reviewed", raw)
    for book in [*BOOKS, "both"]:
        for key in dict.fromkeys(r["reader"] for r in raw):
            sub = [r for r in raw if r["reader"] == key and (book == r["book"] or book == "both")]
            summary.append(
                dict(
                    book=book,
                    reader=key,
                    n=len(sub),
                    accepted=sum(r["accepted"] for r in sub),
                    without_marked=sum(r["accepted"] for r in sub if r["hit"] == "0"),
                    exact=sum(int(r["exact"]) for r in sub),
                    unknown=sum(int(r["unknown"]) for r in sub),
                )
            )
            if book == "both":
                print(summary[-1])
    write("qa_accept", summary)


if __name__ == "__main__":
    score()
