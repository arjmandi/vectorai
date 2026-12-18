"""Rebuild historical answers and locations before joining any new grade."""

import sys

import numpy as np

from src import borage, chervil_store, saffron
from src.almond import HOME
from src.almond_panel import READERS, confirm, labels, pack
from src.caraway import normalized
from src.caraway_labels import visible_gold
from src.chervil_labels import tags
from src.guten import check
from src.saffron_grade import oldtext
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from . import chervil_decide
from .anise_choose import from_paths
from .borage_pair import response
from .common import write
from .fennel_choose import accepted, from_saved
from .pepper_place import read as paths
from .saffron_choices import saved
from .saffron_inputs import choices
from .tarragon_place import read


def history(part):
    a = from_saved(part)
    b = from_paths(part, "anise")
    c = read("original", part)
    d, e, f, _ = choices(part)
    ref, _ = saved(part)
    z = paths(part)
    for i in range(len(a)):
        yield (
            saffron.materialize(a[i], b[i], c[i]),
            saffron.materialize(d[i], e[i], f[i]),
            ref[i],
            z[i],
        )


def issued(part, reader):
    if reader == "chervil":
        return chervil_store.requests(part), accepted(
            chervil_decide.from_file(part), chervil_decide.thresholds()
        )
    return borage.requests(part, reader), accepted(
        borage.from_file(part, reader), borage.thresholds(reader)
    )


def stream(part, readers):
    if tuple(readers) == READERS[:2]:
        grids = history(part)
    else:
        grids = zip(*(from_saved(part, r) for r in readers), strict=True)
    inputs, guesses = zip(*(issued(part, r) for r in readers), strict=True)
    for i, (tag, entries, z) in enumerate(
        zip(tags(part), zip(*inputs, strict=True), grids, strict=True)
    ):
        s, u, title, seen, t = tag
        p = entries[0]
        scores = []
        for q, j in zip(entries, guesses, strict=True):
            check((q.shard, q.j, normalized(q.title)) == (s, u, title) and q.question == p.question)
            check(np.array_equal(q.ids, p.ids) and np.array_equal(q.bits, p.bits))
            scores.append(response(q, j[i], t).ravel())
        book = visible_gold(t, p.ids)
        view = [oldtext(v, book).ravel() for v in z]
        yield (
            title,
            seen,
            np.concatenate([[1, bool(t.long), bool(t.short), bool(t.text)], *scores, *view]).astype(
                "i1"
            ),
        )
        if (i + 1) % 500 == 0:
            print(part, i + 1, flush=True)


def check_source(part):
    q = part.upper()
    check_seals(
        "ALMOND-READ-PLAN",
        "ALMOND-HISTORY-CODE",
        "ALMOND-PANEL-CORE",
        "PEPPER-" + q + "-GRADED",
        "SAFFRON-" + q + "-GRADED",
        "TARRAGON-" + q + "-GRADED",
        "BORAGE-" + q + "-QA",
        "BORAGE-" + q + "-DISPLAY",
        "FENNEL-" + ("GRADED" if part == "eval" else "SELECTED"),
        "CHERVIL-" + ("GRADED" if part == "eval" else "SELECTED"),
        "BORAGE-PAIR-CODE",
        "SAFFRON-GRADE-CODE",
        "PEPPER-GRADE-CODE",
    )


def path(part):
    return HOME / ("prior-" + part + ".npz")


def reopen(part):
    check_seals("ALMOND-" + part.upper() + "-PRIOR")
    (r,) = table("almond_" + part + "_prior")
    f = path(part)
    check(int(r["bytes"]) == f.stat().st_size and digest(f) == r["sha"])
    with np.load(f) as z:
        return dict(z)


def run(part, action):
    check(part in ("val", "eval") and action in ("export", "verify", "replay"))
    check_source(part)
    if action != "replay":
        data = labels(part)
        data.update(pack(stream(part, READERS[:2]), part))
        confirm(data, part, READERS[:2])
        f = path(part)
        h = save(f, data)
        r = dict(
            part=part,
            pages=int(data[part][:, 0].sum()),
            titles=len(data[part]),
            readers=2,
            policies=len(data["names"]),
            direct=int(data["direct"].sum()),
            matched=int((data["matched"] & data["direct"]).sum()),
            bytes=f.stat().st_size,
            sha=h,
        )
        label = "almond_" + part + "_prior"
        if action == "export":
            write(label, [r])
        check(table(label) == [{k: str(v) for k, v in r.items()}])
        print("checked", r, flush=True)
    if action != "export":
        confirm(reopen(part), part, READERS[:2])
    print("verified", part, action)


if __name__ == "__main__":
    run(*sys.argv[1:])
