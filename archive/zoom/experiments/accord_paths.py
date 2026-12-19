"""Locate mistakes before a new design. The diagnosis cannot influence the archived choices."""

import sys
from collections import defaultdict

import numpy as np

from src.accord import CONTROL, NAMES, PRIMARY
from src.beacon import require
from src.beacon_field import POWERS, SIZE
from src.beacon_record import PANELS as ORIGINAL
from src.data import squad
from src.dividend_grade import replace_quote
from src.rescue_grade import breakdown, stages
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS

from .accord_grade import verify
from .common import write
from .reader_replay import compare, records
from .recovery_panels import read
from .verdict_grade import labels

BASE = "accord_small_34_original"
COUNTS = (
    "n",
    "old_reads",
    "new_reads",
    "old_held",
    "new_held",
    "old_hit",
    "new_hit",
    "different",
    "gain",
    "loss",
)
NAMES0 = ("old_f1", "same_vote", "new_f1")
EVENTS = ("free", "started", "stopped", "paid")


def events(book, items):
    a, b, c = (items[k] for k in (CONTROL, BASE, PRIMARY))
    i = np.arange(book.n)
    old, mid, new = (book.quality[i, x.code] for x in (a, b, c))
    src = book.truth[:, 1::2]
    first, last = (x.act.mask > 0 for x in (a, c))
    stage = first.astype(int) * 2 + last.astype(int)
    # Both paid clients run the identical purchase program. Only the terminal vote may differ.
    require(
        np.array_equal(b.act.trace, c.act.trace)
        and np.all(a.act.trace[stage == 3] == b.act.trace[stage == 3])
        and np.all(a.code[first == last] == b.code[first == last])
        and np.all(c.code[~last] == b.code[~last]),
        "Different search paths",
    )

    def available(x):
        return (((x.act.mask[:, None] & POWERS) > 0) & src).any(1)

    data = (
        np.ones(len(i), int),
        SIZE[a.act.mask],
        SIZE[c.act.mask],
        available(a),
        available(c),
        book.truth[i, a.code],
        book.truth[i, c.code],
        a.code != c.code,
        new > old,
        new < old,
    )
    for k, field in (("all", 0), ("late", 2), ("hard", 3)):
        for t, label in enumerate(EVENTS):
            use = book.flags[:, field] & (stage == t)
            yield dict(
                group=k,
                stage=label,
                **{name: int(d[use].sum()) for name, d in zip(COUNTS, data, strict=True)},
                **{name: d[use].sum() for name, d in zip(NAMES0, (old, mid, new), strict=True)},
            )


def collect():
    pending = verify()
    prior = iter(read())
    raw_paths, raw_pairs = [], []
    for panel, n in PANELS.items():
        y, raw, view, items, j, _ = pending.pop(panel)
        if panel in ORIGINAL:
            name, data = next(prior)
            require(name == panel, "Assessment order")
        else:
            data = squad(panel)
        book = labels(panel, y, raw)
        packet = view.quotes.access("equilibrium")(np.arange(n), j)
        scored = replace_quote(
            book, j, view.label(data, j, packet), raw, original=panel in ORIGINAL
        )
        raw_paths.extend(
            dict(panel=panel, **r) for r in breakdown(scored, {k: items[k] for k in NAMES})
        )
        raw_pairs.extend(dict(panel=panel, **r) for r in events(scored, items))
        print("diagnosed", panel, flush=True)
    write("accord_paths", raw_paths)
    write("accord_changes", raw_pairs)


def aggregate(rows, parts, panel, summary):
    idx = defaultdict(dict)
    for r in rows:
        k = r["group"], r["stage"]
        if r["panel"] in parts:
            require(r["panel"] not in idx[k], "Repeat")
            idx[k][r["panel"]] = r
    for group in ("all", "late", "hard"):
        out = []
        for label in EVENTS:
            selection = idx[group, label]
            require(tuple(selection) == parts, "Unpaired changes")
            value = {k: sum(int(r[k]) for r in selection.values()) for k in COUNTS}
            score = {k: sum(float(r[k]) for r in selection.values()) for k in NAMES0}
            n = value["n"]
            require(
                0 <= value["gain"] + value["loss"] <= value["different"] <= n
                and all(0 <= v <= n + 1e-10 for v in score.values())
                and (label not in ("free", "paid") or value["old_reads"] == value["new_reads"])
                and (label not in ("free", "stopped") or value["new_reads"] == 0)
                and (label not in ("free", "started") or value["old_reads"] == 0)
                and (label not in ("free", "paid") or score["old_f1"] == score["same_vote"])
                and (label not in ("free", "stopped") or score["new_f1"] == score["same_vote"]),
                "Invalid changes",
            )
            out.append(dict(panel=panel, group=group, stage=label, **value, **score))
        denominator = sum(v["n"] for v in out)
        for k, name in zip((CONTROL, BASE, PRIMARY), NAMES0, strict=True):
            report = summary[panel, k]
            require(
                abs(
                    float(report["f1" if group == "all" else group])
                    - sum(v[name] for v in out) / denominator
                )
                < 1e-10,
                "Attribution disagrees with reported final answers",
            )
        yield from out


def main():
    check_seals("ACCORD-SERVICE", "ACCORD-GRADES", "ACCORD-REPORT", "ACCORD-PATH-CODE")
    export = len(sys.argv) == 1
    if export:
        collect()
    else:
        require(sys.argv[1:] == ["verify"], "Expected verify")
    summary = {
        (r["panel"], r["method"]): {
            k: float(v) for k, v in r.items() if k not in ("panel", "method")
        }
        for r in records("accord_summary")
    }
    paths, pairs = records("accord_paths"), records("accord_changes")
    sums, detail = [], []
    for panel, parts in COLLECTIONS.items():
        sums.extend(stages(paths, panel, parts, summary))
        detail.extend(aggregate(pairs, parts, panel, summary))
    for k, table in (("accord_stages", sums), ("accord_moves", detail)):
        if export:
            write(k, table)
        compare(records(k), table)
    print("verified", len(detail) + len(sums), "attributions")


if __name__ == "__main__":
    main()
