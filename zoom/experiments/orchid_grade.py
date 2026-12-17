"""Verify every distinct delivery in original characters and score all offers only after commitment."""

import sys
from time import perf_counter as clock

import numpy as np
import orjson

from src.azalea_scope import marker
from src.data import RESULTS
from src.orchid import STAGES, ensure, signature
from src.quotations import protect
from src.velocity_store import check_seals

from .edit_build import get
from .hickory_grade import GRADE, KEYS, METRICS, measure, separate
from .hickory_select import OLD_NAMES, PLANS
from .ladder_data import ROOT
from .ladder_views import sheets
from .orchid_select import choices, elected

PANELS = tuple(k for k in STAGES if k not in ("fit", "dev"))
SAVE = RESULTS / "orchid_grades.npz"
CAUTIONS = ("protected", "broken", "wider", "sliced", "omissions", "omitted_views")


def fixed():
    check_seals(
        "EDIT_BUILD",
        "HICKORY-GRADES",
        "HICKORY-PLANS",
        "ORCHID-GRADE-CODE",
        "AZALEA-SCOPE-CODE",
        *["ORCHID-PLANS-" + k.upper() for k in PANELS],
    )
    methods = list(elected())
    archive = {}
    for k in PANELS:
        with np.load(choices(k)) as z:
            ensure(
                z["methods"].tolist() == methods
                and z["paths"].shape == (STAGES[k], len(methods), 3)
            )
            for part, index, ident, paths in zip(
                z["part"], z["index"], z["id"], z["paths"], strict=True
            ):
                key = str(part)
                archive.setdefault(key, []).append((int(index), str(ident), paths))
    ids = [ident for rows in archive.values() for _, ident, _ in rows]
    separate(ids)
    with np.load(GRADE) as z:
        old = z["methods"].tolist()
        ensure(
            len(ids) == 2139 and z["id"].tolist() == ids and z["plans"].item() == signature(PLANS)
        )
        ensure(z["part"].tolist() == [part for part, v in archive.items() for _ in v])
        ensure(z["metrics"].tolist() == list(METRICS) and not set(OLD_NAMES).intersection(methods))
        columns = [old.index(k) for k in (*OLD_NAMES, *KEYS)]
        return methods, archive, z["paths"][:, columns], z["values"][:, columns]


def markers(doc, row, plans):
    from src.quotations import NEGATION

    narrow = np.asarray([bool(NEGATION.search(s)) for s in doc.sentences])
    blocked = [np.asarray([marker(w) for w in parts]) for parts in doc.words]
    wide = np.array([v.any() for v in blocked])
    guard = protect(doc.words)
    seen = {}
    totals = []
    for plan in plans:
        items = []
        for j, k in enumerate(plan):
            if (j, k) not in seen:
                view = row.views[j][k]
                ensure(not guard.scope.omitted(view))
                v = np.zeros(len(CAUTIONS), "i")
                for q in doc.group.quote(view):
                    i = q.sentence
                    cut = int(q.start != 0 or q.stop != len(doc.words[i]))
                    if narrow[i]:
                        v[0] += 1
                        v[1] += cut
                    if wide[i]:
                        v[2] += 1
                        v[3] += cut
                        v[4] += int(blocked[i].sum() - blocked[i][q.start : q.stop].sum())
                v[5] = v[4] > 0
                ensure(v[1] == 0)
                seen[j, k] = v
            items.append(seen[j, k])
        totals.append(items)
    return totals


def main(verify):
    methods, archive, old_plan, old_value = fixed()
    start = clock()
    sections = []
    ids = []
    values = []
    paths = []
    caution = []
    at = 0
    for part, plans in archive.items():
        labels = orjson.loads((ROOT / f"held-{part}.json").read_bytes())
        for doc, ref, (i, ident, p) in zip(sheets(part), labels, plans, strict=True):
            row = get(part, i, True)
            ensure(i == doc.i and row.identifier == ident == doc.identifier == ref["id"])
            menu = dict(zip(methods, map(tuple, p.tolist()), strict=True))
            for j, k in enumerate(OLD_NAMES):
                menu[k] = tuple(old_plan[at, j].tolist())
            witness = {
                (part, ident, k): old_value[at, j, :3] for j, k in enumerate((*OLD_NAMES, *KEYS))
            }
            locations, results, _ = measure(doc, row, ref, menu, witness)
            ensure(not witness)
            ensure(
                np.array_equal(old_plan[at], locations[len(methods) :])
                and np.array_equal(old_value[at], results[len(methods) :])
            )
            caution.append(markers(doc, row, locations[: len(methods)]))
            values.append(results[: len(methods)])
            paths.append(locations[: len(methods)])
            at += 1
            ids.append(ident)
            sections.append(part)
        print(part, at, round(clock() - start, 2), flush=True)
    ensure(at == sum(STAGES[k] for k in PANELS))
    out = dict(
        digests=[signature(choices(k)) for k in PANELS],
        old=signature(GRADE),
        id=ids,
        part=sections,
        methods=methods,
        metrics=METRICS,
        cues=CAUTIONS,
        paths=np.array(paths, "i"),
        values=np.array(values, float),
        checks=np.array(caution, "i"),
    )
    if not verify and not SAVE.exists():
        np.savez_compressed(SAVE, **out)
    with np.load(SAVE) as z:
        ensure(set(z.files) == set(out) and all(np.array_equal(z[k], v) for k, v in out.items()))
    print("verified", at, out["values"].shape, out["checks"].shape, signature(SAVE))


if __name__ == "__main__":
    main("--verify" in sys.argv)
