"""Grade only sealed decisions. Freeze both choices on development before opening the test."""

import sys
import time

import numpy as np

from src.guten import WIDTHS
from src.scope_pair import OUT, check, lock, save, sha, stamp
from src.xp_budget import development, labels
from src.xp_data import PARTS, SIZES, emit, read
from src.xp_eval import (
    BOOK,
    LEXICAL,
    OUTCOMES,
    RAW,
    SUPPLY,
    WORK,
    grade_book,
    methods,
    outcomes,
    scope_input,
)
from src.xp_place import Page

from .xp_place import PINS, opened, sample
from .xp_source import reopen

SEALS = (*PINS, "XPROVENCE-ANALYSIS-PLAN", "XPROVENCE-PLACED", "XPROVENCE-GRADE-CODE")


def path(part):
    check(part in PARTS)
    return OUT / f"xp_{part}_clusters.npz"


def grade_books(part, z, items):
    from .guten_data import catalog
    from .guten_enroll import targets
    from .guten_marks import labels as reference

    lock("GUTEN-MATCH", "GUTEN-DATA")
    split = "val" if part == "books_dev" else "test"
    keys = reference(split)
    results, raw, coverage, books = [], [], [], []
    i = 0
    count = 0
    for meta in catalog(split):
        shelf, marks, task = targets(meta, keys)
        page = Page.from_text(shelf.chunks)
        check(len(marks) == len(task.spans) == 30)
        one = []
        for mark, spans in zip(marks, task.spans, strict=True):
            check(items[i].book == int(meta["book"]))
            row, audit, reach, unique = grade_book(
                shelf, page.guard, mark, spans, items[i], sample(z, i)
            )
            one.append(row)
            raw.append(audit)
            coverage.append(reach)
            count += unique
            i += 1
        results.append(np.sum(one, axis=0))
        books.append(int(meta["book"]))
    metrics = np.asarray(results, dtype="i4")
    supply = np.stack(coverage).reshape(len(books), 30, -1).sum(axis=1)
    check(i == len(items) and len(books) * 30 == i)
    if split == "test":
        check(len(books) == 60 and int(supply[:, 0].sum()) == 1501)
    check((metrics[:, : len(labels(True)), :, 0] <= supply[:, None, 2:]).all())
    check(not metrics[:, :, :, BOOK.index("broken") : BOOK.index("partial") + 1].any())
    return dict(
        metrics=metrics,
        metric_names=np.asarray(BOOK),
        books=np.asarray(books),
        denom=np.full((len(books), 1), 30, int),
        names=np.asarray(methods(True)),
        supply=supply,
        levels=np.asarray(SUPPLY),
        raw=np.sum(raw, axis=0),
        affected=np.sum(np.stack(raw) > 0, axis=0),
        raw_names=np.asarray(RAW),
    ), dict(unique=int(count))


def restore_inputs(split, items, z):
    from src.lantana import pieces, receipt, samples
    from src.sumac_data import table

    from .lantana_inputs import compare, started
    from .lantana_read import observed
    from .lobelia_read import read as earlier

    codec, rows, info, base = started(split)
    masks, ptr, length, scores = observed(split)
    index = methods(False).index(LEXICAL)
    previous = earlier("grouped", split)
    check(
        previous.shape == (len(rows), 4, 3)
        and np.array_equal(scores[ptr[:-1, None] + masks], previous)
    )
    display, ids, address = info
    check(len(rows) == len(items) == len(display))
    check(np.array_equal(ids, masks) and np.array_equal(address, ptr))
    evidence = [v for v in table("lantana_blocks") if v["part"] == split]
    # At most one hash table per split. Keys are complete byte strings. Equal lengths
    # or equal hashes alone cannot identify two sequences.
    tokens = {}
    by_id = []
    budgets = []
    counts = []
    audit = []
    total = 0
    for (a, b), entry in zip(pieces(ptr), evidence, strict=True):
        p, ix = samples(codec, rows, info, base, a, b)
        compare(dict(part=split, **receipt(p, ix, a, b)), entry)
        check(np.array_equal(p.length, length[ptr[a] : ptr[b]]))
        for i in range(a, b):
            item = items[i]
            check(rows[i].question == item.question and (rows[i].passage,) == item.texts)
            selected, work, raw, frames = scope_input(item, sample(z, i), display[i], masks[i])
            local = np.column_stack((np.zeros(len(selected), int), selected))
            read_at = local + ptr[i]
            check((read_at < ptr[i + 1]).all() and np.array_equal(local[index], masks[i]))
            keys = np.array(list(frames))
            encoded = codec.encode_batch([(frames[u], item.question) for u in keys])
            total += len(frames)
            exact = np.full(display[i].size, -1, dtype="i8")
            for c, line in zip(keys, encoded, strict=True):
                j = ptr[i] - ptr[a] + c
                code = p.ids[p.ptr[j] : p.ptr[j + 1]]
                check(np.array_equal(line.ids, code))
                if c in masks[i]:
                    for w in np.flatnonzero(masks[i] == c):
                        k = base.lookup[i, w]
                        check(np.array_equal(code, base.ids[base.ptr[k] : base.ptr[k + 1]]))
                exact[c] = tokens.setdefault(code.tobytes(), len(tokens))
            check((exact[local] >= 0).all())
            budget = work.copy()
            budget[:, :, WORK.index("tokens")] = length[read_at[:, 1:]]
            by_id.append(exact[local].T)
            budgets.append(budget)
            counts.append(read_at.T)
            audit.append(raw)
        print(split, "restored", b, int(ptr[b]), flush=True)
    loc = np.stack(counts)
    score = scores[loc]
    check(loc.shape == (len(items), 4, len(methods(False))))
    token = np.stack(by_id)
    costs = np.stack(budgets)
    check(np.array_equal(score[:, :, index], previous))
    match = costs[:, :, :, WORK.index("agreements")].transpose(0, 2, 1).astype(bool)
    expected = previous[:, 1:, None, :]
    check(((score[:, 1:] == expected).all(-1) | ~match).all())
    check(((token[:, 1:] == token[:, 1:, index, None]) | ~match).all())
    check(np.array_equal(match, loc[:, 1:] == loc[:, 1:, index, None]))
    stats = dict(
        ledger=len(scores),
        tokens=int(length.sum()),
        restored=total,
        distinct=len(tokens),
        matches=int(match.sum() - len(items) * 3),
        panels=len(evidence),
        addresses=stamp(dict(loc=loc)),
        logits=stamp(dict(score=score)),
    )
    return score, token, costs, np.stack(audit), stats


def grade_scope(part, z, items):
    from src.lilac import structure
    from src.myrtle import labels as truth

    from .lilac_inputs import dataset

    split = part.split("_")[1]
    score, token, costs, raw, stats = restore_inputs(split, items, z)
    rows = dataset(split)
    x = outcomes(rows, score, token)
    check(len(rows) == len(items))
    # Do not silently interpret an answer from a blank passage as a grounded answer.
    ok = score[:, 1:].argmax(-1) == truth(rows)[:, None, None]
    blank = costs[:, :, :, WORK.index("empty")].transpose(0, 2, 1).astype(bool)
    groups = structure(rows)
    hits = np.stack([ok[list(v.values())].all(0) for v in groups.values()])
    nonempty = np.stack([~blank[list(v.values())].any(0) for v in groups.values()])
    check(np.array_equal(hits.sum(0), x["values"].sum(0)[1:, :, 2]))
    x.update(
        names=np.array(methods(False)),
        raw=raw.sum(0),
        affected=(raw > 0).sum(0),
        raw_names=np.array(RAW),
        work=costs.sum(0),
        work_names=np.array(WORK),
        blank_correct=(blank & ok).sum(0).T,
        groups_with_blank=(~nonempty).sum(0).T,
        blank_win=(hits & ~nonempty).sum(0).T,
        groups_lost=(hits[:, :-1] & ~hits[:, 1:]).sum(0).T,
        groups_gained=(~hits[:, :-1] & hits[:, 1:]).sum(0).T,
    )
    j = methods(False).index(LEXICAL)
    identical_full = x["work"][:, 2, WORK.index("agreements")] == len(items)
    check(np.all(x["metrics"][:, identical_full, 2] == x["metrics"][:, j, None, 2]))
    check(np.array_equal(np.diff(hits.sum(0).T, axis=1), x["groups_gained"] - x["groups_lost"]))
    if split == "test":
        lock("LOBELIA-GRADED")
        check(
            x["denom"].sum(0).tolist()
            == [2057, 1402, 7240, 1402, 1402, 1402] + [1107] * 6 + [461] * 2
        )
        check(int(x["open"]) == 89)
        check(x["pop"].sum(0).tolist() == [1107, 157, 938, 12])
        with np.load(OUT / "lobelia_passages.npz", allow_pickle=False) as actual:
            for k, axis in dict(values=2, moves=1, pairs=2, all_three=1).items():
                check(np.array_equal(x[k].take(j, axis=axis), actual[k].take(1, axis=axis)), k)
            for k in ("open", "count", "pop"):
                check(np.array_equal(x[k], actual[k]), k)
        check(x["metrics"].sum(0)[j, :, 0].tolist() == [644, 722, 732])
    return x, stats


def audit(x, part):
    book = part.startswith("books")
    check(x["names"].tolist() == list(methods(book)))
    check(x["raw_names"].tolist() == list(RAW) and x["raw"].shape == (2, len(RAW)))
    check(x["metric_names"].tolist() == list(BOOK if book else OUTCOMES))
    check((x["affected"] <= x["raw"]).all() and (x["affected"] <= SIZES[part]).all())
    n, k = len(x["denom"]), len(x["names"])
    check(x["metrics"].shape == (n, k, 3, len(x["metric_names"])))
    check((x["metrics"] >= 0).all() and (x["denom"] >= 0).all())
    check(x["denom"][:, 0 if book else 2].sum() == SIZES[part])
    check((x["metrics"][:, :, :, 0] <= x["denom"][:, None, None, 0]).all())
    if not book:
        check(x["work_names"].tolist() == list(WORK))
        check(x["work"].shape == (k, 3, len(WORK)))
    # The short view is identical for independent decisions and nested decisions.
    h = len(labels(book)) // 2
    check(np.array_equal(x["metrics"][:, :h, 0], x["metrics"][:, h : 2 * h, 0]))


def data(part):
    split = part.split("_")[1]
    lock("XPROVENCE-" + split.upper() + "-GRADED")
    v = next(r for r in read(split + "_ledger") if r["part"] == part)
    check(sha(path(part)) == v["sha"])
    with np.load(path(part), allow_pickle=False) as z:
        x = dict(z)
    check(stamp(x) == v["digest"])
    audit(x, part)
    return x


def choose(mode):
    rows = []
    for task in ("books", "scope"):
        x = data(task + "_dev")
        book = task == "books"
        n = len(labels(book))
        counts = x["metrics"].sum(0)[:n, :, 0]
        for j in development(counts, book):
            rows.append(
                dict(
                    task=task,
                    index=j,
                    policy=x["names"][j],
                    maximum_sum=int(counts[j].sum()),
                    worst=int(counts[j].min()),
                    **{f"at_{w}": int(v) for w, v in zip(WIDTHS, counts[j], strict=True)},
                )
            )
    emit("selection", rows, mode)
    for row in rows:
        print(row, flush=True)


def run(split, mode):
    if split == "choose":
        return choose(mode)
    check(mode in ("export", "verify") and split in ("dev", "test"))
    lock(*SEALS)
    if split == "test":
        lock("XPROVENCE-SELECTION")
        choose("verify")
    clocks = []
    for task in ("books", "scope"):
        part = task + "_" + split
        z = opened(part)
        items = reopen(part)
        started = time.perf_counter()
        x, meta = (grade_books if task == "books" else grade_scope)(part, z, items)
        seconds = time.perf_counter() - started
        audit(x, part)
        save(path(part), x, mode)
        row = dict(
            part=part,
            questions=len(items),
            clusters=len(x["denom"]),
            sha=sha(path(part)),
            digest=stamp(x),
        )
        emit(part + "_checks", [dict(part=part, **meta)], mode)
        clocks.append((row, dict(part=part, seconds=seconds)))
        print(mode, row, meta, round(seconds, 3), flush=True)
    emit(split + "_ledger", [p for p, t in clocks], mode)
    emit(split + "_time_" + mode, [t for p, t in clocks], "export")


if __name__ == "__main__":
    run(*sys.argv[1:])
