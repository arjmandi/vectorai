"""Choose on each reader's prior selection split. The official scorer sees literal replies."""

import csv
import hashlib
import sys
import tempfile
from collections import defaultdict

import numpy as np

from src.absence import HOME, flags, ordered
from src.data import RESULTS
from src.rates_view import PRICES, View, also, text

from .absence_data import entries
from .absence_grade import decisions, groups, summary
from .absence_judge import evaluator, source, validate
from .absence_offer import load
from .common import write
from .half_effects import counts, scores
from .rates_input import panel, path, records

FOLDS = (*range(10), "closed")
MAIN = ("selected_two", "previous", "single", "selected_one")
PRIMARY = (
    ("selected_two", "previous"),
    ("selected_two", "single"),
    ("selected_two", "selected_one"),
    ("selected_one", "previous"),
)


def base(mode):
    return "flow_many" if mode == "closed" else "many"


def fee(mode):
    c = decisions(mode)
    return c[base(mode)].cut, c[base(mode) + "_single"].cut


def load_fields(mode, job):
    with (RESULTS / f"rates_{mode}_input.csv").open() as f:
        target = next(r for r in csv.DictReader(f) if r["split"] == job)
    if hashlib.sha256(path(mode, job).read_bytes()).hexdigest() != target["sha256"]:
        raise ValueError("Field was changed")
    return View.load(records(mode, job))


def rate_menu(view, cut, single):
    empty = [()] * view.n
    yield "single", float("inf"), also(empty, view.highest, cut, view.best)
    yield "separate_single", single, also(empty, view.highest, single, view.best)
    yield "uniform_cut", cut, view.level(cut)
    for p in PRICES:
        q = view.level(p)
        yield f"uniform_{p}", p, q
        yield f"two_{p}", p, also(q, view.highest, cut, view.best)


def evaluate(items, outputs):
    scores = []
    raw = []
    for example, c in zip(items, outputs, strict=True):
        reply = text(example.text, c)
        raw.append(reply)
        scores.append(
            (
                *flags(example.answers, reply),
                int(ordered(example.answers, reply)),
                int(bool(reply)),
                len(c),
                len(reply),
            )
        )
    return np.asarray(scores, dtype="i"), raw


def choose(menu, two):
    choices = [
        r
        for r in menu
        if r["method"].startswith("two_" if two else "uniform_")
        or (two and r["method"] == "single")
    ]
    return max(choices, key=lambda r: (r["f1"], r["price"]))


def selection():
    summary_rows = []
    menu = []
    for mode in FOLDS:
        job = panel(mode)
        w = load_fields(mode, job)
        data = list(entries(mode, job))
        current = []
        for name, p, c in rate_menu(w, *fee(mode)):
            arr, _ = evaluate(data, c)
            current.append(dict(mode=mode, split=job, method=name, price=p, **summary(arr)))
        menu.extend(current)
        for two in (False, True):
            winner = choose(current, two)
            summary_rows.append(dict(type="two" if two else "one", **winner))
            print(
                mode, summary_rows[-1]["type"], winner["method"], round(winner["f1"], 5), flush=True
            )
    write("rates_menu", menu)
    write("rates_selection", summary_rows)


def selected(mode):
    with (RESULTS / "rates_selection.csv").open() as f:
        picked = {r["type"]: r["method"] for r in csv.DictReader(f) if r["mode"] == str(mode)}
    if set(picked) != {"one", "two"}:
        raise ValueError("Missing selected price")
    return picked


def audit(mode, w, offers, old):
    return dict(
        mode=mode,
        n=w.n,
        single=sum(
            int(v != (o.best,) if o.best else v != ()) for v, o in zip(w.best, offers, strict=True)
        ),
        many=sum(int(v != o.multiple) for v, o in zip(w.level(0), offers, strict=True)),
        peak=sum(int(p != o.score()) for p, o in zip(w.highest, offers, strict=True)),
        issued=sum(
            int(v != (o.spans(True) if o.score() > fee_ else ()))
            for v, o, fee_ in zip(old, offers, [fee(mode)[0]] * len(old), strict=True)
        ),
    )


def readout(mode, w, ref):
    data = list(entries(mode, "test"))
    ids, _, _ = groups(data)
    picked = selected(mode)
    prior = load(mode, "test", base(mode))
    cut, single = fee(mode)
    final = [o.spans(True) if o.score() > cut else () for o in prior]
    one = [o.spans(False) if o.score() > cut else () for o in prior]
    prior_two = [o.spans(False) if o.score() > single else () for o in prior]
    old = also(w.level(0), w.highest, cut, w.best)
    match = audit(mode, w, prior, old)
    arrays = {}
    details = []
    checked = []
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        gold = source(mode, tmp)

        def record(name, arr, raw):
            for subset in ("all", "one_value", "multiple_values", "distinct"):
                mask = ids[subset]
                if len(mask):
                    details.append(dict(mode=mode, method=name, group=subset, **summary(arr[mask])))
            if name in MAIN:
                arrays[name] = arr[:, :4].astype("B")
                r = summary(arr)
                truth = np.array([r[k] for k in ("precision", "recall", "f1")])
                checked.append(dict(mode=mode, method=name, **validate(ref, gold, raw, truth)))

        for name, c in (("previous", final), ("single", one), ("previous_single", prior_two)):
            record(name, *evaluate(data, c))
        for name, _p, c in rate_menu(w, cut, single):
            arr, raw = evaluate(data, c)
            record("computed_single" if name == "single" else name, arr, raw)
            for label, rule in picked.items():
                if name == rule:
                    record("selected_" + label, arr, raw)
    if set(arrays) != set(MAIN):
        raise KeyError("Incomplete recording")
    np.savez_compressed(RESULTS / f"rates_{mode}_paired.npz", **arrays)
    return details, match, checked


def trials():
    ref = evaluator()
    outcomes = []
    matches = []
    checked = []
    costs = []
    paths = []
    retention = []
    for mode in FOLDS:
        w = load_fields(mode, "test")
        fees = [*PRICES, fee(mode)[0]]
        for r in w.verify(fees):
            costs.append(dict(mode=mode, **r))
        info, grid = w.audit(PRICES)
        paths.append(dict(mode=mode, **info))
        retention.extend(dict(mode=mode, **r) for r in grid)
        summary_rows, match, audit_rows = readout(mode, w, ref)
        matches.append(match)
        checked.extend(audit_rows)
        outcomes.extend(summary_rows)
        print(mode, info, match, flush=True)
    for key, rows in [
        ("detail", outcomes),
        ("issued", matches),
        ("judge", checked),
        ("parity", costs),
        ("paths", paths),
        ("retention", retention),
    ]:
        write(f"rates_{key}", rows)
    write("rates_grade", totals(outcomes))


def totals(outcomes):
    all_ = defaultdict(list)
    for r in outcomes:
        all_["closed" if r["mode"] == "closed" else "open", r["group"], r["method"]].append(r)
    results = []
    for (job, group, name), pool in all_.items():
        if len(pool) != (1 if job == "closed" else 10):
            raise ArithmeticError("Wrong number of folds")
        r = {}
        for key in pool[0]:
            if key in ("mode", "group", "method"):
                continue
            op = np.mean if key in ("precision", "recall", "f1", "em", "strict", "tnr") else sum
            r[key] = op([v[key] for v in pool])
        results.append(dict(study=job, group=group, method=name, **r))
    return results


def contrast(draws=5000, seed=619088):
    groups = []
    for mode in range(10):
        with (
            np.load(RESULTS / f"rates_{mode}_paired.npz") as f,
            np.load(RESULTS / f"absence_{mode}_paired.npz") as before,
        ):
            mat = np.stack([f[name] for name in MAIN], axis=1)
            np.testing.assert_array_equal(mat[:, MAIN.index("previous")], before["many"][:, :4])
            groups.append(counts(mat, before["role"]))
    roles = sorted(set.union(*(set(v) for v in groups)))
    table = np.zeros((len(roles), len(groups), len(MAIN), 5))
    for k, data in enumerate(groups):
        for role, m in data.items():
            table[roles.index(role), k] = m
    point = scores(table.sum(0)[None])[0]
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(roles), np.full(len(roles), 1 / len(roles)), draws)
    sim = scores((w @ table.reshape(len(roles), -1)).reshape(draws, *table.shape[1:]))
    rows = []
    for a, b in PRIMARY:
        i, j = MAIN.index(a), MAIN.index(b)
        x = sim[:, i, 0] - sim[:, j, 0]
        lo, hi, c, d = np.quantile(
            x, [0.025, 0.975, 0.025 / len(PRIMARY), 1 - 0.025 / len(PRIMARY)]
        )
        rows.append(
            dict(
                method=a,
                reference=b,
                mean=point[i, 0],
                base=point[j, 0],
                delta=point[i, 0] - point[j, 0],
                lo=lo,
                hi=hi,
                lower=c,
                upper=d,
                categories=len(roles),
                draws=draws,
                seed=seed,
            )
        )
    write("rates_effects", rows)
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    {"choose": selection, "test": trials, "effects": contrast}[sys.argv[1]]()
