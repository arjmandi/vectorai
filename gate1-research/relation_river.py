"""One wrong source despite a correct answer string at the required location. Development only."""

import json
from time import perf_counter as clock

import numpy as np
from drop_data import align
from drop_grade import grade
from relation_assets import shared
from relation_blocks import collection
from relation_full import restore
from relation_head import Head
from relation_trial import names
from surface_fit import ROOT
from surface_grade import decoded
from surface_map import project
from surface_public import nearest

from common import save_json, verify


def main():
    start = clock()
    m, tok, p, d, static, nets, public = shared()
    head = Head(m)
    path, folder = names("dev", 1, 1792)
    row = json.loads(path.read_text())
    raw = collection(tok)[0]["dev"][1]
    doc = align(tok, raw)
    assert doc.uid == row["uid"] and row["teacher"]["top1"] == len(doc.ids)
    arm = row["outcomes"]["field"]
    w = verify(folder / "field", arm["sha256"]).read_bytes()
    h, _, _ = restore(w, m, p, static, nets, public)
    u, _, _ = project(h, m, p, d)
    y = nearest(u, d)
    changed = np.flatnonzero(y != doc.ids)
    assert len(changed) == len(doc.ids) - arm["top1"] == 66
    j = 1
    query = doc.question_rows[j]
    assert query["qid"] == arm["failure"]["qid"]
    excerpt = type(doc)(doc.text, doc.ids, [query], doc.uid, doc.group)

    def score(ids):
        locations = head.spans(tok, ids, [query["question"]])
        result = grade(excerpt, tok, ids, locations)["trace"][0]
        return result

    good = score(doc.ids)
    bad = score(y)
    assert good == row["teacher"]["trace"][j] and bad == arm["trace"][j]
    assert good["verified"] and not bad["verified"]
    print(query["question"][:100], good["range"], bad["range"], flush=True)
    records = []
    for i in changed:
        fixed = y.copy()
        fixed[i] = doc.ids[i]
        corrupted = doc.ids.copy()
        corrupted[i] = y[i]
        a = score(fixed)
        b = score(corrupted)
        r = dict(i=int(i), fixed=a, corrupted=b)
        if a["verified"] or not b["verified"]:
            r.update(
                original=decoded(tok, doc.ids[i : i + 1])[:32],
                replacement=decoded(tok, y[i : i + 1])[:32],
            )
            print(
                i,
                repr(r["original"]),
                repr(r["replacement"]),
                a["verified"],
                b["verified"],
                flush=True,
            )
        records.append(r)
    save_json(
        ROOT / "relation-river.json",
        dict(
            uid=doc.uid,
            qid=query["qid"],
            question=query["question"][:110],
            teacher=good,
            field=bad,
            tests=records,
            repairs=sum(r["fixed"]["verified"] for r in records),
            breaks=sum(1 - r["corrupted"]["verified"] for r in records),
            elapsed_s=clock() - start,
        ),
    )


if __name__ == "__main__":
    main()
