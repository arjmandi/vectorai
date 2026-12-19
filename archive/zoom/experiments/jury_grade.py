"""Grade only after limiting policies to replies already obtained."""

from hashlib import sha256

import numpy as np

from src.finish_contract import INTACT
from src.jury import changes
from src.jury_choose import DIRECT, METHODS, PROJECTED, run
from src.vertex_study import verify

from .common import write
from .damage_inputs import records
from .jury_choose import observed, panel_for, sequence
from .jury_fit import data_for, truth
from .jury_inputs import HOME

DIAGNOSTICS = ("em", "cosine", "agree", "support", "sufficient", "contradiction")
COMPARATORS = ("latest", "consensus", "single", "pair", "project_pair", "difference")
PRIMARY = "project_difference"


def semantic(ids):
    d = {
        (int(r["item"]), r["role"]): [float(r[k]) for k in DIAGNOSTICS]
        for r in records("finish_test_base_answers")
        if r["role"] in INTACT
    }
    return np.array([[d[q, j] for j in INTACT] for q in ids])


def confirm(family, order, data):
    validation = {
        r["method"]: r["digest"] for r in records("jury_choices") if r["family"] == family
    }
    selected, detail = run(observed(panel_for(family), data), data["known"], order)
    with np.load(HOME / (family + "-choice.npz")) as doc:
        for name, value in selected.items():
            if sha256(value.tobytes()).hexdigest() != validation.pop(name) or not np.array_equal(
                doc[name], value
            ):
                raise ValueError("Check replay decisions")
    if validation or tuple(selected) != METHODS:
        raise ValueError("Choice missing")
    return selected, detail


def errors(family, detail, seen):
    for t, (preds, _, raw) in detail.items():
        truth = changes(seen[:, :, : t + 1])
        i, j = np.triu_indices(t + 1, 1)

        def mse(v, truth=truth, i=i, j=j):
            return ((truth - v)[:, :, i, j] ** 2).mean(axis=-1)

        m = {"field": mse(raw)}
        for k, v in preds.items():
            m[k] = mse(changes(v))
        for name in PROJECTED:
            x, y = preds[name], preds["project_" + name]
            distance = (changes(x - y)[:, :, i, j] ** 2).mean(axis=-1)
            if np.any(m["project_" + name] + distance > m[name] + 2e-11):
                raise ArithmeticError("Projection failed to improve squared differences")
        if np.any(m["field"] < m["difference"] - 1e-12):
            raise ArithmeticError("Cyclic energy did not vanish")
        for name, a in m.items():
            yield dict(
                family=family, prefix=t + 1, method=name, mse=a.mean(), rmse=np.sqrt(a.mean())
            )


def effects(family, work, scores):
    _, index = np.unique(work, return_inverse=True)
    count = np.bincount(index)
    sample = np.random.default_rng(58607).integers(len(count), size=(20000, len(count)))
    mass = count[sample].sum(axis=1)
    for k in COMPARATORS:
        x = scores[PRIMARY] - scores[k]
        totals = np.bincount(index, weights=x)
        boot = totals[sample].sum(axis=1) / mass
        lo, hi, left, right = np.quantile(boot, [0.025, 0.975, 0.025 / 12, 1 - 0.025 / 12])
        yield dict(
            family=family,
            method=PRIMARY,
            against=k,
            mean=x.mean(),
            lo=lo,
            hi=hi,
            lower=left,
            upper=right,
            works=int((totals > 1e-12).sum()),
            losses=int((totals < -1e-12).sum()),
        )


def report(family):
    panel = panel_for(family)
    order = sequence(family)
    data = data_for(panel)
    ids = data["ids"]
    groups = ids // 100000
    chosen, detail = confirm(family, order, data)
    y = truth(panel, ids)
    other = semantic(ids) if family == "found" else None
    n = len(ids)
    r, k = order.shape
    x = np.arange(n)[:, None, None]
    seen = y[:, order]
    best = np.maximum.accumulate(seen, axis=2)
    oracle = np.empty((n, r, k), int)
    for t in range(k):
        winners = t - seen[:, :, : t + 1][:, :, ::-1].argmax(axis=2)
        oracle[:, :, t] = order[np.arange(r)[None, :], winners]
    chosen["oracle"] = oracle
    checks = {r["rule"]: r for r in records("damage_summary") if r["family"] == family}
    seconds = data["seconds"][:, order].cumsum(axis=2)
    final = {}
    summaries = []
    bywork = []
    for method, choices in chosen.items():
        value = y[x, choices]
        gap = value - seen
        initial = seen[:, :, :1]
        decline = np.maximum.accumulate(value, axis=2) - value
        harm = np.maximum.accumulate(decline, axis=2)
        summary = dict(
            f1=value,
            improved=value > initial,
            harmed=value < initial,
            falls=harm > 0,
            lost=harm,
            replaced=choices != order[None, :, :],
            better=gap > 0,
            worse=gap < 0,
            regret=best - value,
            missed=best > value,
            abstain=~data["known"][x, choices],
            seconds=seconds,
        )
        if other is not None:
            summary.update(zip(DIAGNOSTICS, np.moveaxis(other[x, choices], -1, 0), strict=True))
        units = {name: v.mean(axis=1) for name, v in summary.items()}
        final[method] = units["f1"][:, -1]
        if method in DIRECT:
            for a, b in [
                ("f1", "final"),
                ("harmed", "harmed"),
                ("falls", "falls"),
                ("regret", "regret"),
                ("seconds", "seconds"),
            ]:
                if abs(units[a][:, -1].mean() - float(checks[method][b])) > 2e-10:
                    raise ArithmeticError(f"Different previous result {family} {method} {a}")
        for t in range(k):
            row = dict(family=family, method=method, prefix=t + 1, questions=n, paths=r)
            for name in (*summary.keys(), *DIAGNOSTICS):
                row[name] = units[name][:, t].mean() if name in units else ""
            summaries.append(row)
        for book in sorted(set(groups)):
            group = groups == book
            row = dict(family=family, method=method, book=book, n=group.sum())
            for name in (*summary.keys(), *DIAGNOSTICS):
                row[name] = units[name][group, -1].mean() if name in units else ""
            bywork.append(row)
    comparisons = list(effects(family, groups, final)) if family != "book" else []
    return summaries, bywork, list(errors(family, detail, seen)), comparisons


def main():
    for name in ("JURY-OBSERVED", "JURY-GRADE-CODE", "DAMAGE-RESULTS"):
        verify(name + ".sha256")
    results = [report(f) for f in ("found", "given", "book")]
    for name, rows in zip(
        ("scores", "works", "errors", "effects"), zip(*results, strict=True), strict=True
    ):
        write("jury_" + name, [r for subset in rows for r in subset])
        print(name, sum(map(len, rows)), flush=True)


if __name__ == "__main__":
    main()
