"""Fixed comparisons of an uncompressed read, its hybrids, and every prior packed response."""

import numpy as np

from .response_audit import SOURCES, WRITE, check
from .response_cross import ALL, FORMATS, menu
from .response_display import Method, methods
from .response_oracle import route_panel
from .response_score import groups, rate


def name(w, a, r, f):
    return Method(w if a != ALL or r != ALL else ALL, a, r, f).name()


def complete(f):
    return name(ALL, ALL, ALL, f)


def hidden(f):
    return name("hidden", "hidden", "hidden", f)


def comparisons():
    """The first side always restores a component or compares with the direct control."""
    for f in FORMATS:
        exact = complete(f)
        yield "hidden", exact, hidden(f)
        if f != "packed":
            yield "precision", complete(f + "64"), exact
        for w in SOURCES:
            for a in WRITE:
                yield "last_address", exact, name(w, a, ALL, f)
                yield "last_reader", exact, name(w, ALL, a, f)
                for r in WRITE:
                    prior = name(w, a, r, f)
                    yield "both", exact, prior
                    yield "address", name(w, ALL, r, f), prior
                    yield "reader", name(w, a, ALL, f), prior


def indices(full_labels, prior):
    check(list(full_labels) == [m.name() for m in menu()])
    check(list(prior[: len(methods())]) == [m.name() for m in methods()])
    labels = list(full_labels)
    added = [i for i, k in enumerate(prior) if k not in labels]
    labels.extend(prior[i] for i in added)
    lookup = {name: i for i, name in enumerate(labels)}
    check(len(labels) == len(lookup) == len(prior) + 53)
    return np.array(added), labels, lookup


def selection(lookup, prior):
    packed = groups(prior)["all_packed_response"]
    old = [lookup[prior[i]] for i in packed]
    touched = [
        lookup[m.name()] for m in menu() if m.format == "packed" and ALL in (m.reader, m.address)
    ]
    diag = [
        lookup[m.name()] for m in menu() if m.format != "packed" and ALL in (m.reader, m.address)
    ]
    earlier = [lookup[m.name()] for m in methods() if m.writer in SOURCES]
    rows = dict(
        compact=old,
        full_or_one_side=touched,
        extended=old + touched,
        extended_diagnostics=earlier + touched + diag,
    )
    check([len(v) for v in rows.values()] == [184, 17, 201, 269])
    return rows


def combine_status(fresh, prior, stage):
    add, labels, lookup = indices(fresh["labels"], prior["labels"])
    check(
        np.array_equal(fresh["book"], prior["book"])
        and np.array_equal(fresh["required"], prior["required"])
    )
    if stage == "rank":
        check(np.array_equal(fresh["fields"], prior["fields"]))
        columns = ["any3", "complete8", "complete32"]
        key = [list(fresh["fields"]).index(k) for k in columns]
        x = np.concatenate([fresh["values"], prior["values"][:, add]], axis=1)[:, :, key]
        top = np.concatenate([fresh["top"], prior["top"][:, add]], axis=1)
    else:
        check(
            np.array_equal(fresh["limit"], prior["limit"])
            and np.array_equal(fresh["ceiling"], prior["ceiling"])
        )
        columns = list(map(str, fresh["limit"][0]))
        check(np.all(fresh["limit"] == fresh["limit"][0]))
        hits = np.concatenate([fresh["hits"], prior["hits"][:, add]], axis=1)
        x = (hits == fresh["required"][:, None, None]).astype("d")
        top = None
    check(x.shape == (len(fresh["book"]), len(labels), len(columns)) and np.isin(x, [0, 1]).all())
    return x, lookup, columns, top, selection(lookup, prior["labels"])


def routes(merged, masks):
    for stage, (x, ix, columns, _, choices) in merged.items():
        yield from route_panel(x, choices, ix[hidden("packed")], masks, stage, columns)


def effects(stage, panel, take, weight):
    x, ix, columns, top, choices = panel
    by_title = x[take]
    comparisons0 = [(k, a, b, ix[a], ix[b]) for k, a, b in comparisons()]
    check(len(set(comparisons0)) == len(comparisons0) == 197)
    focus = [row for row in comparisons0 if row[0] in ("hidden", "precision")]
    views = [(y, by_title[:, :, i]) for i, y in enumerate(columns)]
    if stage != "rank":
        views.append(("average", by_title.mean(axis=2)))
    columns_to_use = sorted({i for _, _, _, a, b in comparisons0 for i in (a, b)})
    address = {k: i for i, k in enumerate(columns_to_use)}
    for outcome, v in views:
        family = 1 if stage == "rank" or outcome == "average" else len(columns)
        # Study both sides separately for retrieval at three and for the primary display.
        wanted = (
            comparisons0
            if outcome == "any3" or (stage == "short" and outcome == "average")
            else focus
        )
        raw = weight @ v[:, columns_to_use]
        for kind, left, right, i, j in wanted:
            a, b = v[:, i], v[:, j]
            changed = -1
            if top is not None:
                changed = int((top[take, i] != top[take, j]).any(axis=1).sum())
            yield dict(
                stage=stage,
                outcome=outcome,
                part=kind,
                first=left,
                second=right,
                changed3=changed,
                first_only=int((a > b).sum()),
                second_only=int((a < b).sum()),
                **rate(raw[:, address[i]], raw[:, address[j]], family),
            )
        # The exact upper bound can be much larger than the best individual action.
        for key in ("compact", "full_or_one_side", "extended", "extended_diagnostics"):
            possible = v[:, choices[key]].max(axis=1)
            ref = v[:, ix[hidden("packed")]]
            yield dict(
                stage=stage,
                outcome=outcome,
                part="ideal",
                first=key,
                second=hidden("packed"),
                changed3=-1,
                first_only=int((possible > ref).sum()),
                second_only=int((ref > possible).sum()),
                **rate(weight @ possible, weight @ ref, family),
            )
