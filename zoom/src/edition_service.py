"""A three-view reader on a prepared static edition and a paid response function."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np
import orjson

from .boundary_buy import execute, prepare
from .dictionary_index import Listing, ranked, take
from .edition_review import Study, priority
from .edition_spend import predictions, purchases
from .whole_rank import calc


def nominate(book, questions, tables, models, selector, features):
    listings = [
        book.request(questions[a : a + 16], tables, models) for a in range(0, len(questions), 16)
    ]
    li = Listing(
        np.concatenate([t.ids for t in listings]),
        {k: np.concatenate([t.raw[k] for t in listings]) for k in features},
        {},
    )
    scores = calc(selector, li.features(features))
    return li.ids, scores.astype("d"), book.text.sizes[li.ids]


def plan(study, settings, decide, direct):
    size = settings["anchor"]
    method = settings["kind"]
    n = len(study.prior)
    order = np.broadcast_to(np.arange(64), (n, 64))
    if method == "number":
        widths = np.full(n, size, "i")
    elif method == "buyer":
        op = settings["option"]
        g = predictions(study, decide.law, direct, [op])
        widths, _ = purchases(study, g[op], size)
    elif method == "list":
        options = settings["options"]
        g = prepare(study, decide.law, 8, options["names"])
        rule = execute(study, g, anchor=size, **options)
        widths, order = rule.width, rule.order
    else:
        raise ValueError("Check controller")
    paid = np.argsort(order, axis=1) < widths[:, None]
    cap = int(study.tokens[:, :size].sum())
    if (study.tokens * paid).sum() > cap or not np.array_equal(widths, paid.sum(1)):
        raise ArithmeticError("Review budget")
    return order, widths, paid, cap


def formatted(text, ids, score, price, words):
    a = take(ids, ranked(score)[:, :32])
    b = take(ids, ranked(priority(score, words, price))[:, :32])
    counts = (np.cumsum(text.sizes[b], axis=1) <= 1024).sum(axis=1)
    output = []
    for r, q, k in zip(a, b, counts, strict=True):
        spans = (r[:8], r, q[:k])
        output.append(orjson.dumps([orjson.Fragment(text.format(v)) for v in spans]))
    return a, b, counts, output


def verify(text, a, b, counts, output):
    for ids, row, k, answer in zip(a, b, counts, output, strict=True):
        assert text.sizes[row[:k]].sum() <= 1024
        if k < len(row):
            assert text.sizes[row[: k + 1]].sum() > 1024
        for expected, result in zip((ids[:8], ids, row[:k]), orjson.loads(answer), strict=True):
            assert [x[0] for x in result] == list(expected)
            assert all(text.docs[j] == v and text.offsets[j] == p for j, p, v in result)


@dataclass
class Source:
    text: object
    token: object
    tape: object
    ids: np.ndarray
    study: Study
    pairs: object


def quote(book, token, tape, questions, inputs):
    ids, prior, words = inputs
    sel = ranked(prior)[:, :64]
    pairs = tape.ask(token, questions, take(ids, sel))
    study = Study(prior, words, sel, pairs.prices)
    return Source(book.text, token, tape, ids, study, pairs)


def service(source, option, decide, direct, reader):
    start = clock()
    book = source.study
    order, bill, mask, cap = plan(book, option, decide, direct)
    t1 = clock()
    i, j = np.nonzero(mask)
    tokens = [source.pairs.row(u, v) for u, v in zip(i, j, strict=True)]
    price = np.asarray([len(x) for x in tokens], "i")
    assert np.array_equal(price, book.tokens[i, j])
    t2 = clock()
    values = np.full(book.tokens.shape, np.nan, "d")
    if tokens:
        values[i, j] = reader(tokens)
    t3 = clock()
    if not np.array_equal(mask, np.isfinite(values)):
        raise ArithmeticError("Missing or unpaid score")
    nominated = Study(book.prior, book.words, take(book.positions, order), take(book.tokens, order))
    setting = option["after"]
    u = decide.adjust(nominated, take(values, order), bill, setting["rule"])
    a, b, k, answer = formatted(source.text, source.ids, u, setting["price"], book.words)
    end = clock()
    verify(source.text, a, b, k, answer)
    return (
        a,
        b,
        dict(
            buy=t1 - start,
            pack=t2 - t1,
            infer=t3 - t2,
            finish=end - t3,
            budget=cap,
            spent=price.sum(),
            pairs=len(i),
            late=(j >= 32).sum(),
            skipped=(bill == 0).sum(),
            output=sum(map(len, answer)),
        ),
    )
