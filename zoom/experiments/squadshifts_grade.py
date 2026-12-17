"""Grade the locked services and retain the article-level inputs for a public replay."""

import csv
import gc
import gzip
import io
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import SIZE
from src.beacon_record import digest
from src.conduit_grade import attribution, substitutions
from src.conduit_policy import JOINT, MAIN, OLD, RETURN
from src.data import OUT, RESULTS, Panel, squad
from src.dividend_grade import replace_quote
from src.rescue_grade import breakdown
from src.squadshifts import PANELS, SECTIONS
from src.squadshifts_grade import codes_to_grades, diagnostic, weights
from src.squadshifts_observe import KINDS, folder
from src.squadshifts_rules import METHODS, RETURNED
from src.velocity_store import check_seals
from src.verdict_grade import Answers

from .beacon_grade import grades
from .feather_grade import evaluate, points
from .reader_replay import load, records
from .squadshifts_data import datasets
from .squadshifts_service import inputs
from .squadshifts_validate import decisions


def panels(pilot):
    if pilot:
        a = squad("check")
        n = 432
        yield (
            "design",
            Panel(
                a.docs[:192],
                a.queries[:n],
                a.ids[:n],
                a.cluster[:n],
                a.labels[:n],
                a.refs[:n],
                a.title[:192],
            ),
        )
        return
    work = records("squadshifts_device")
    prior = records("squadshifts_inputs")
    for (name, request, panel, stamp), row, initial in zip(datasets(), work, prior, strict=True):
        require(
            row["panel"] == name
            and {k: str(v) for k, v in stamp.items()} == initial
            and all(row[k] == str(v) for k, v in request.audit().items()),
            "Reference data changed",
        )
        yield name, panel


def load_inputs(name):
    state, view, paid = inputs(name)
    data, menu, items = decisions(name, state, view)
    file = folder(name) / "events.npz"
    if name in PANELS:
        row = next(r for r in records("squadshifts_audit") if r["panel"] == name)
        require(
            digest(file) == row["events_sha"] and file.stat().st_size == int(row["bytes"]),
            "Wrong counterfactual paths",
        )
    with np.load(file) as h:
        event = dict(h)
    return state, view, paid, menu, items, event


def books(data, state, view, paid):
    w = state.words
    ids = w.addresses
    require(
        len(data.queries) == len(ids) and len(data.docs) == len(w.dp) - 1, "Incorrect references"
    )
    source = data.labels[:, None] == ids
    f = grades(state.y, paid, data.docs, ids, data.refs)
    book = Answers.make(state.y, paid, f, source, data.cluster)
    choices = {"main_locator": book}
    for key in (*KINDS, "main"):
        packet, j = view.record(key)
        coords = points(ids, w.dp, state.spans, packet, j)
        proposal = evaluate(data, np.arange(len(ids)), ids, coords)
        edited = replace_quote(book, j, proposal, paid, original=True)
        if key == "main":
            require(np.array_equal(edited.quality, book.quality), "Original word score changed")
        choices[key] = edited
    return book, choices


def record(name, data, summary, grouped, out):
    state, view, paid, codes, items, event = load_inputs(name)
    book, options = books(data, state, view, paid)
    n = book.n
    for key in METHODS:
        a = items[key]
        scored = options[RETURNED[key]]
        value = scored.score(a.act.mask, a.code)
        require(np.array_equal(a.act.billed, value["tokens"]), "Incorrect paid cost")
        rows = [dict(panel=name, method=key, **t) for t in scored.by_article(value)]
        grouped[key].extend(rows)
        counts = np.bincount(SIZE[a.act.mask], minlength=9)
        summary["counts"].append(
            dict(panel=name, method=key, **{f"buy{j}": int(v) for j, v in enumerate(counts)})
        )
        summary["paths"].extend(dict(panel=name, **t) for t in breakdown(scored, {key: a}))
    summary["diagnostic"].extend(
        dict(panel=name, **t) for t in diagnostic(book, options, items, view)
    )
    old, new = items[OLD], items[MAIN]
    summary["moves"].extend(
        dict(panel=name, **t)
        for t in substitutions(
            options["equilibrium"],
            options["exchange"],
            old.act.mask,
            new.act.mask,
            old.code,
            new.code,
        )
    )
    f = out / f"squadshifts-fixed-{name}.npz"
    storage = codes_to_grades(book, options, codes)
    np.savez_compressed(f, **storage)
    with np.load(f) as h:
        require(all(np.array_equal(v, h[k]) for k, v in storage.items()), "Lost fixed inputs")
    fixed = storage["counts"]
    summary["dictionary"].append(
        dict(
            panel=name,
            n=n,
            methods=codes.shape[1],
            groups=len(fixed),
            distinct=len(storage["values"]),
            raw=storage["slots"].size * 8,
            bytes=f.stat().st_size,
            sha=digest(f),
        )
    )
    print("graded", name, n, len(fixed), fixed.sum(0), f.stat().st_size, flush=True)
    return options, event, len(fixed)


def adapt(ready, sections, dest, reps):
    for name, parts in sections.items():
        sizes = [ready[p][2] for p in parts]
        draws = weights(sizes, reps)
        delta = np.zeros((len(JOINT), len(draws), 5))
        lo = 0
        for p, m in zip(parts, sizes, strict=True):
            bank, event, _ = ready[p]
            w = draws[:, lo : lo + m]
            for k, method in enumerate(JOINT):
                rule = method if method != OLD else RETURN
                delta[k] += attribution(bank[RETURNED[method]], event, rule, w)
            lo += m
        file = dest / f"squadshifts-shifts-{name}.npz"
        np.savez_compressed(file, delta=delta)
        with np.load(file) as h:
            require(np.array_equal(h["delta"], delta), "Lost corrections")
        print("reallocated", name, delta.shape, file.stat().st_size, flush=True)
        del draws, delta
        gc.collect()


def publish(summary, grouped, where):
    for name, rows in summary.items():
        with (where / ("squadshifts_" + name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    file = where / "squadshifts_articles.csv.gz"
    with gzip.GzipFile(filename=str(file), mode="wb", mtime=0) as g, io.TextIOWrapper(g) as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(grouped.values()))[0].keys())
        writer.writeheader()
        for v in grouped.values():
            writer.writerows(v)
    require(dict(load("squadshifts", where)) == dict(grouped), "Article totals changed")


def main(pilot=False):
    if not pilot:
        check_seals(
            "SQUADSHIFTS-PLAN",
            "SQUADSHIFTS-INPUTS",
            "SQUADSHIFTS-CAPTURE",
            "SQUADSHIFTS-OPEN",
            "SQUADSHIFTS-SERVICE",
            "SQUADSHIFTS-AUDIT",
            "SQUADSHIFTS-GRADE-CODE",
        )
    out = folder("design") if pilot else OUT
    grouped, summary, ready = defaultdict(list), defaultdict(list), {}
    for panel, data in panels(pilot):
        ready[panel] = record(panel, data, summary, grouped, out)
        gc.collect()
    require(tuple(grouped) == METHODS, "Missing grades")
    publish(summary, grouped, out if pilot else RESULTS)
    adapt(ready, {"design": ("design",)} if pilot else SECTIONS, out, 100 if pilot else 10000)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    main(len(sys.argv) == 2)
