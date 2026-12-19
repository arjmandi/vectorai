"""One surprising development answer. Test every subset of changes in the independent packet."""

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
    path, folder = names("dev", 0, 2048)
    row = json.loads(path.read_text())
    raw = collection(tok)[0]["dev"][0]
    doc = align(tok, raw)
    assert doc.uid == row["uid"] and row["teacher"]["top1"] == len(doc.ids)
    arm = row["outcomes"]["row"]
    w = verify(folder / "row", arm["sha256"]).read_bytes()
    h, _, _ = restore(w, m, p, static, nets, public)
    u, _, _ = project(h, m, p, d)
    y = nearest(u, d)
    changed = np.flatnonzero(y != doc.ids)
    assert len(changed) == len(doc.ids) - arm["top1"] == 3
    pairs = list(zip(arm["trace"], row["teacher"]["trace"], strict=True))
    j = next(i for i, (a, b) in enumerate(pairs) if a["verified"] and not b["verified"])
    query = doc.question_rows[j]
    subset = type(doc)(doc.text, doc.ids, [query], doc.uid, doc.group)
    cases = []
    for mask in range(1 << len(changed)):
        pos = changed[((mask >> np.arange(len(changed))) & 1).astype(bool)]
        z = doc.ids.copy()
        z[pos] = y[pos]
        ranges = head.spans(tok, z, [query["question"]])
        info = grade(subset, tok, z, ranges)
        trace = info["trace"][0]
        if mask == 0:
            assert trace == pairs[j][1]
        if mask == (1 << len(changed)) - 1:
            assert trace == pairs[j][0]
        answer = decoded(tok, z[slice(*ranges[0])])
        cases.append(dict(mask=mask, positions=pos.tolist(), trace=trace, answer=answer[:55]))
        print(mask, pos.tolist(), answer[:55], trace["verified"], flush=True)
    differences = [
        dict(
            i=int(i),
            original=decoded(tok, doc.ids[i : i + 1]),
            predicted=decoded(tok, y[i : i + 1]),
        )
        for i in changed
    ]
    save_json(
        ROOT / "relation-lesion.json",
        dict(
            source=doc.uid,
            qid=query["qid"],
            question=query["question"][:110],
            changes=differences,
            cases=cases,
            elapsed_s=clock() - start,
        ),
    )


if __name__ == "__main__":
    main()
