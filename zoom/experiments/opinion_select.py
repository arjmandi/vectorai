"""Development only. Fix both response distributions and select the direct expenditure rule."""

import hashlib
import json

import numpy as np

from experiments.clause_calibrate import DEST, outfile
from experiments.clause_inference import write
from src.clause_bert import prepare
from src.clause_data import CACHE, ROOT, raw, read
from src.opinion_buy import CONTROLS, PRIMARY, buy, features, order, out_of_fold, price
from src.opinion_law import KEYS, SPLITS, blend, decision, show
from src.opinion_scores import columns, evidence, expectation, objective, pairs, point, selected

FIRST = (0.0, 0.15, 0.30, 0.50)
SECOND = (0.20, 0.40, 0.60, 0.80, 1.0)
READERS = ("shared", "lexical", "external")
OUT = ROOT / "output" / "opinions"
LOCK = OUT / "choices.json"


def model(name, stage):
    with np.load(outfile(name, stage)) as data:
        return {k: data[k] for k in KEYS}


def inputs(book):
    work = prepare(raw(book.name)["documents"], book.keys, book.claims)
    # Obtain all costs from text and questions, then verify the independent invoice.
    costs = price(book, work)
    with np.load(CACHE / f"external-{book.name}.npz") as f:
        check = f["lengths"]
    if not np.array_equal(check, np.array([(w.doc, w.topic, len(w.ids)) for w in work])):
        raise ValueError("Mismatched windows")
    return work, costs


def select(book, answers, a, b, weights, stage):
    candidates = []
    for alpha in weights:
        x = blend(book, a, b, alpha)
        stats = evidence(book, answers, x)
        c = columns(book, answers, show(book, x))
        for code in SPLITS:
            guess = decision(x, code, a, b)
            row = dict(
                stage=stage, weight=alpha, code=code, **stats, **selected(answers.tag, guess, c)
            )
            candidates.append(dict(**row, objective=objective(row)))
    top = min(candidates, key=lambda q: (-q["objective"], q["weight"], q["code"]))
    parts = dict(alpha=top["weight"], code=top["code"])
    print(stage, top, flush=True)
    return parts, blend(book, a, b, **parts), candidates


def fingerprint():
    names = {f: hashlib.sha256((DEST / (f + ".json")).read_bytes()).hexdigest() for f in READERS}
    if json.loads((DEST / "external.json").read_bytes())["calibration"] != "scale":
        raise ValueError("The second reader requires an independent score transform")
    return names


def check():
    data = json.loads(LOCK.read_bytes())
    if (
        data["calibration"] != fingerprint()
        or data["primary"] != PRIMARY
        or data["direct"] not in CONTROLS
    ):
        raise ValueError("The forecasts have changed")
    return data


def run():
    book = read("dev")
    groups = order(book.text)
    answers = book.marks()
    shared, lexical, s = [model(name, "dev") for name in READERS]
    _, costs = inputs(book)
    first, u, a = select(book, answers, shared, lexical, FIRST, "first")
    paid, v, b = select(book, answers, u, s, SECOND, "specialist")
    mask = show(book, u)
    full = show(book, v)
    prior, use = pairs(answers.tag, u["guess"], columns(book, answers, mask))
    after, _ = pairs(answers.tag, v["guess"], columns(book, answers, full))
    base, x = features(book, u, mask, shared, lexical, costs)
    estimated, spec = out_of_fold(book.text, x, after["inspection"] - prior["inspection"])
    offers = {**base, **estimated}
    assert sorted(offers) == sorted((PRIMARY, *CONTROLS))
    rows = []
    for name, payment in offers.items():
        z = buy(groups, costs, payment, [8])[0]
        scores = point(expectation(prior, after, z), use)
        rows.append(dict(method=name, bought=z.sum(), padded=512 * costs[z].sum(), **scores))
    winner = min(
        [k for k in rows if k["method"] in CONTROLS],
        key=lambda q: (-q["inspection"], -q["signed"], q["method"]),
    )
    print(
        "direct",
        winner["method"],
        round(winner["inspection"], 6),
        "primary",
        round(rows[0]["inspection"], 6),
        flush=True,
    )
    data = dict(
        first=first,
        paid=paid,
        direct=winner["method"],
        primary=PRIMARY,
        regression=spec,
        calibration=fingerprint(),
    )
    OUT.mkdir(exist_ok=True, parents=True)
    LOCK.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    write("opinion_candidates", a + b)
    write("opinion_select", rows)
    assert data == check()


if __name__ == "__main__":
    run()
