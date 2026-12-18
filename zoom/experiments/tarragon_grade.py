"""Grade the fixed article and transfer comparisons from immutable source placements."""

import sys

import numpy as np

from src import borage, chervil_store, ginger, ginger_choose
from src.caraway import normalized, read
from src.chervil_labels import tags
from src.data import RESULTS
from src.ginger_labels import Gold
from src.ginger_read import MODES
from src.guten import WIDTHS, check
from src.tarragon_labels import NAMES, gather
from src.tarragon_stats import PANELS, describe, pack, paired, select
from src.tulip import save
from src.velocity_store import check_seals

from . import tarragon_place, tarragon_transfer
from .anise_choose import from_paths
from .common import write
from .fennel_choose import from_saved, public
from .tarragon_controls import STEM


def articles(part):
    before = [from_saved(part, k) for k in ("fennel", "borage")]
    planned = [from_paths(part, k) for k in ("anise", STEM)]
    new = [tarragon_place.read(mode, part) for mode in MODES]
    decisions = [tarragon_place.inputs(mode, part)[1] for mode in MODES]
    for j, (e, f, (s, pos, title, seen, t)) in enumerate(
        zip(chervil_store.requests(part), borage.requests(part), tags(part), strict=True)
    ):
        check((e.shard, e.j, normalized(e.title)) == (s, pos, title))
        views = [ginger_choose.merge(x[j], y[j]) for x, y in zip(before, planned, strict=True)]
        yield gather(title, seen, (e, f), [u[j] for u in decisions], views, [v[j] for v in new], t)


def english():
    check_seals("GINGER-LOCK-PLAN", "GINGER-EVAL-PREDICTIONS", "GINGER-GRADED")
    flags = ginger.load_np(ginger.HOME / "overlap.npz", ginger.public("overlap")[0]["sha"])["flags"]
    states = [ginger_choose.frozen(mode) for mode in MODES]
    new = [tarragon_transfer.published(mode) for mode in MODES]
    data = [ginger_choose.requests(m) for m in MODES]
    gold = read(ginger.GOLD, ginger.inventory()["labels"])
    for j, (a, b, flag, g) in enumerate(zip(*data, flags, gold, strict=True)):
        src, e = a
        other, f = b
        check(j == e.j == f.j and src.ids == other.ids)
        views = [ginger_choose.merge(d["first"][j], d["extra"][j]) for d in states]
        yield gather(
            src.title,
            not flag.any(),
            (e, f),
            [d["issued"][j] for d in states],
            views,
            [v[j] for v in new],
            Gold.make(src, g),
            src,
        )


def audit(part, rows):
    current = {(r["part"], r["name"], r["width"]): r["text"] for r in rows}
    keys = set()
    if part == "english":
        for row in ginger.public("screens"):
            key = (row["part"], row["mode"] + "_" + row["view"], int(row["width"]))
            check(current[key] == float(row["text"]))
            keys.add(key)
        check(len(keys) == 3 * 632 * 3)
    else:
        for stem, reader, name in (
            ("fennel", "original", "name"),
            ("borage", "trained", "name"),
            ("anise", "original", "policy"),
        ):
            for row in public(stem + "_" + part + "_screens"):
                key = (row["part"], reader + "_" + row[name], int(row["width"]))
                check(current[key] == float(row["text"]))
                keys.add(key)
        check(len(keys) == len(PANELS[part]) * 452 * len(WIDTHS))
    return len(keys)


def run(part, action):
    check(part in PANELS and action in ("export", "replay", "verify"))
    base = "tarragon_" + part
    check_seals(
        "TARRAGON-PLAN",
        "TARRAGON-PLACE-PLAN",
        "TARRAGON-PLACE-CODE",
        "TARRAGON-CONTROLS-PLAN",
        "TARRAGON-GRADE-PLAN",
        "TARRAGON-GRADE-CODE",
        "GINGER-DECIDE-CODE",
        "GINGER-GRADE-CODE",
        "FENNEL-GRADE-CODE",
        "ANISE-PATH-CODE",
    )
    if part == "english":
        check_seals(
            "TARRAGON-TRANSFER-PLAN",
            "TARRAGON-TRANSFER-CODE",
            "TARRAGON-ORIGINAL-ENGLISH",
            "TARRAGON-TRAINED-ENGLISH",
            "GINGER-GRADED",
            "GINGER-LOCK-PLAN",
            "GINGER-EVAL-PREDICTIONS",
        )
    else:
        key = part.upper()
        check_seals(
            "TARRAGON-ORIGINAL-" + key + "-PATHS",
            "TARRAGON-TRAINED-" + key + "-PATHS",
            "TARRAGON-CONTROL-" + key,
            "BORAGE-" + key + "-PAIRED",
            "ANISE-" + key + "-PATHS",
            "BORAGE-SCORE-CODE",
            "CHERVIL-DECIDE-CODE",
            "FENNEL-CHOOSE-CODE",
        )
    if part != "val":
        check_seals("TARRAGON-VAL-GRADED")
    if action != "export":
        check_seals("TARRAGON-" + part.upper() + "-GRADED")
    file = RESULTS / (base + "_groups.npz")
    if action != "replay":
        known = pack(english() if part == "english" else articles(part), part)
        if action == "export":
            save(file, known)
    with np.load(file) as z:
        d = dict(z)
    if action != "replay":
        check(set(d) == set(known) and all(np.array_equal(known[k], v) for k, v in d.items()))
        del known
    results = {}
    if part == "val":
        decision = select(d)
        results["selected"] = [dict(key=k, name=NAMES[v], index=v) for k, v in decision.items()]
    else:
        decision = {r["key"]: NAMES.index(r["name"]) for r in public("tarragon_val_selected")}
        check(set(decision) == {"original", "trained", "fixed"})
    rows, pairs = [], []
    for k in PANELS[part]:
        rows += describe(d, k)
        pairs += paired(d, k, decision)
        print(part, k, len(rows), len(pairs), flush=True)
    count = audit(part, rows)
    results.update(screens=rows, paired=pairs)
    for k, v in results.items():
        name = base + "_" + k
        if action == "export":
            write(name, v)
        check(public(name) == [{a: str(x) for a, x in r.items()} for r in v])
    print("verified", part, action, count, decision, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
