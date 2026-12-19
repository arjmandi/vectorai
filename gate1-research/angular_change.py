"""Compare the two versions of the development reader. Grade after reconstructing the words."""

import json
from time import perf_counter as clock

import numpy as np
from angular_reader import restore as revised
from drop_data import align
from relation_assets import shared
from relation_blocks import collection
from relation_full import restore
from relation_trial import names
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from surface_map import project
from surface_public import nearest

from common import save_json, verify


def changes(i, cap, bank, raw):
    m, tok, p, d, static, nets, public = bank
    original, folder = names("dev", i, cap)
    before = json.loads(original.read_text())
    after = json.loads((ROOT / f"angular-grade-{cap}.json").read_text())
    assert before["uid"] == raw.uid == after["uid"]
    doc = align(tok, raw)

    def prediction(entry, root, reader):
        r = entry["outcomes"]["field"]
        w = verify(root / "field", r["sha256"]).read_bytes()
        z, _, _ = reader(w, m, p, static, nets, public)
        u, _, _ = project(z, m, p, d)
        y = nearest(u, d)
        assert np.sum(y == doc.ids) == r["top1"]
        return y, r["trace"]

    a, s = prediction(before, folder, restore)
    b, t = prediction(after, CACHE / "angular-packets" / str(cap), revised)
    teacher = before["teacher"]["trace"]
    changes = []
    for j, (aa, bb, cc, qq) in enumerate(zip(s, t, teacher, doc.question_rows, strict=True)):
        assert aa["qid"] == bb["qid"] == cc["qid"] == qq["qid"]
        if aa["verified"] == bb["verified"]:
            continue

        def piece(y, pos):
            return decoded(tok, y[slice(*pos)])[:45]

        source = aa if aa["verified"] else bb
        loc = source["range"]
        changes.append(
            dict(
                index=j,
                question=qq["question"][:110],
                qid=aa["qid"],
                change=bb["verified"] - aa["verified"],
                teacher=cc["verified"],
                range=loc,
                before=piece(a, aa["range"]),
                after=piece(b, bb["range"]),
                source=piece(doc.ids, loc),
                old_here=piece(a, loc),
                new_here=piece(b, loc),
                after_located=bb["located"],
                before_located=aa["located"],
            )
        )
    gained = sum(r["change"] > 0 for r in changes)
    lost = len(changes) - gained
    old_wrong = a != doc.ids
    new_wrong = b != doc.ids
    assert (
        gained - lost
        == after["outcomes"]["field"]["verified"] - before["outcomes"]["field"]["verified"]
    )
    result = dict(
        i=i,
        cap=cap,
        corrected=int((old_wrong & ~new_wrong).sum()),
        corrupted=int((new_wrong & ~old_wrong).sum()),
        persistent=int((old_wrong & new_wrong).sum()),
        changed=int((a != b).sum()),
        gained=gained,
        lost=lost,
        details=changes,
    )
    print(i, gained, lost, result["corrected"], result["corrupted"], flush=True)
    return result


def main():
    start = clock()
    bank = shared()
    docs = collection(bank[1])[0]["dev"]
    results = [changes(i, cap, bank, docs[i]) for i, cap in enumerate((2048, 1792))]
    save_json(ROOT / "angular-change.json", dict(records=results, elapsed_s=clock() - start))


if __name__ == "__main__":
    main()
