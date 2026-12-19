"""Report ordinary accuracy and the cost of giving full lists higher priority."""

import json
import sys
import tempfile
from time import perf_counter

import numpy as np

from src.absence import HOME
from src.data import RESULTS
from src.plural import LEVELS, prepare

from .absence_data import entries
from .absence_grade import groups, summary
from .absence_judge import evaluator, source, validate
from .common import write
from .plural_fit import outcomes, plan_path, predictions
from .rates_grade import evaluate, fee, load_fields, rate_menu, selected, totals

WEIGHTS = (1, 2, 4, 8)
CONTROLS = ("single", "previous", "short", "numeric")
CHECKS = (*CONTROLS, "full", "utility_4", "selected_one")
PRIMARY = (
    *(("full", other, "f1") for other in CONTROLS),
    *(("full", other, "multi") for other in (*CONTROLS, "selected_one")),
    ("utility_4", "full", "multi"),
)


def propose(fold, q, plan):
    scores = predictions(fold, q, plan)
    picks = {
        "single": q.fixed[:, 0],
        "previous": q.fixed[:, LEVELS.index(0)],
        "fixed": q.fixed[:, plan["selected"]],
        **{name: q.pick(scores[name]) for name in ("short", "numeric", "full")},
    }
    prior = None
    for w in WEIGHTS:
        current = q.pick(scores["alone"] + w * scores["multiple"])
        picks[f"utility_{w}"] = current
        if prior is not None and (
            (scores["multiple"][current] < scores["multiple"][prior]).any()
            or (scores["alone"][current] > scores["alone"][prior]).any()
        ):
            raise ArithmeticError("Predicted tradeoff lost its order")
        prior = current
    return picks


def oracles(data, q):
    hits, multi = outcomes(q, data).T
    sizes = np.fromiter(map(len, q.options), dtype=int)
    count = np.asarray([len(x.answers) for x in data])
    actual = np.repeat(count[q.rows], np.diff(q.ptr))
    if not (multi == (actual > 1)).all():
        raise ValueError("Wrong grouping")
    return dict(
        count=q.pick(-np.abs(actual - sizes)),
        reachable=q.pick(hits),
    )


def group_summary(arrays, ids, jobs, fold):
    rows = []
    for method, arr in arrays.items():
        one = arrays["single"]
        original = arrays["previous"]
        auxiliary = jobs[method]
        for key in ("all", "one_value", "multiple_values", "distinct"):
            mask = ids[key]
            if not len(mask):
                continue
            both = arr[mask]
            correct = both[:, 0].astype(bool)
            prior = one[mask, 0].astype(bool)
            old = original[mask, 0].astype(bool)
            multi = both[:, 6] > 1
            rows.append(
                dict(
                    mode=fold,
                    group=key,
                    method=method,
                    **summary(both),
                    words=int(auxiliary[mask].sum()),
                    multiple=int(multi.sum()),
                    incorrect_extra=int((multi & ~correct).sum()),
                    won_single=int((~prior & correct).sum()),
                    lost_single=int((prior & ~correct).sum()),
                    won_previous=int((~old & correct).sum()),
                    lost_previous=int((old & ~correct).sum()),
                )
            )
    return rows


def run(fold, ref):
    plan = json.loads(plan_path(fold).read_text())
    data = list(entries(fold, "test"))
    ids, _, _ = groups(data)
    start = perf_counter()
    view = load_fields(fold, "test")
    a = perf_counter()
    q = prepare([x.request() for x in data], view, plan["cut"])
    b = perf_counter()
    picked = propose(fold, q, plan)
    c = perf_counter()
    replies = {k: q.render(v, len(data)) for k, v in picked.items()}
    snapshot = dict(
        fold=fold,
        rows=len(data),
        accepted=len(q.rows),
        offers=len(q.options),
        choices=int((np.diff(q.ptr) > 1).sum()),
        maximum=int(np.diff(q.ptr).max()),
        load=a - start,
        prepare=b - a,
        choose=c - b,
    )
    for k, v in oracles(data, q).items():
        replies[k] = q.render(v, len(data))
    chosen = selected(fold)
    for name, _, response in rate_menu(view, *fee(fold)):
        for mode, price in chosen.items():
            if name == price:
                replies["selected_" + mode] = response
    arrays, words = {}, {}
    checks = []
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        gold = source(fold, tmp)
        for k, r in replies.items():
            arr, raw = evaluate(data, r)
            arrays[k] = arr
            words[k] = np.fromiter((len(s.split()) for s in raw), dtype=int)
            if k in CHECKS:
                expected = summary(arr)
                truth = np.asarray([expected[m] for m in ("precision", "recall", "f1")])
                checks.append(dict(fold=fold, method=k, **validate(ref, gold, raw, truth)))
            if k != "selected_one" and not np.array_equal(arr[:, 5], arrays["single"][:, 5]):
                raise ArithmeticError("Raw refusal changed")
    with np.load(RESULTS / f"rates_{fold}_paired.npz") as saved:
        for name in saved.files:
            np.testing.assert_array_equal(arrays[name][:, :4], saved[name])
    summary_rows = group_summary(arrays, ids, words, fold)
    compact = {k: v[:, :4].astype("B") for k, v in arrays.items()}
    multi = np.array([len(x.answers) > 1 for x in data])
    np.savez_compressed(RESULTS / f"plural_{fold}_paired.npz", subset=multi, **compact)
    print(snapshot, flush=True)
    return summary_rows, checks, snapshot


def grade():
    ref = evaluator()
    raw, checks, clocks = [], [], []
    for i in range(10):
        detail, verified, profile = run(i, ref)
        raw.extend(detail)
        checks.extend(verified)
        clocks.append(profile)
    write("plural_detail", raw)
    write("plural_grade", totals(raw))
    write("plural_official", checks)
    write("plural_choices", clocks)


def groups_by_role(fold):
    with (
        np.load(RESULTS / f"plural_{fold}_paired.npz") as saved,
        np.load(RESULTS / f"absence_{fold}_paired.npz") as counts,
    ):
        roles, mask = counts["role"], saved["subset"]
        values = np.stack([saved[key] for key in CHECKS], axis=1)
    if not (values[:, :, 3] == values[:, :1, 3]).all():
        raise ValueError("Mixed tasks")
    first = values[..., 0]
    items = np.stack(
        (
            first,
            values[..., 2],
            values[..., 3],
            first * mask[:, None],
            np.broadcast_to(mask[:, None], first.shape),
        ),
        axis=-1,
    )
    return {r: items[roles == r].sum(0) for r in np.unique(roles)}


def rates(values):
    tp, answers, truth, lists, multiple = np.moveaxis(values, -1, 0)
    if (truth <= 0).any() or (multiple.sum(1) <= 0).any():
        raise ValueError("Empty resample")
    return dict(f1=(2 * tp / (answers + truth)).mean(1), multi=lists.sum(1) / multiple.sum(1))


def effects(draws=10000, seed=41370):
    tasks = [groups_by_role(f) for f in range(10)]
    labels = sorted(set.union(*(set(t) for t in tasks)))
    if len(labels) != 120 or len(PRIMARY) != 10:
        raise ValueError("Check fold plan")
    values = np.zeros((len(labels), 10, len(CHECKS), 5), float)
    for j, fold in enumerate(tasks):
        for role, n in fold.items():
            values[labels.index(role), j] = n
    point = rates(values.sum(0)[None])
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), draws)
    sim = rates((w @ values.reshape(len(labels), -1)).reshape(draws, *values.shape[1:]))
    output = []
    for method, other, metric in PRIMARY:
        i, j = CHECKS.index(method), CHECKS.index(other)
        difference = sim[metric][:, i] - sim[metric][:, j]
        lo, hi, c, d = np.quantile(difference, [0.025, 0.975, 0.0025, 0.9975])
        x, y = point[metric][0, [i, j]]
        output.append(
            dict(
                metric=metric,
                method=method,
                reference=other,
                mean=x,
                base=y,
                delta=x - y,
                lo=lo,
                hi=hi,
                lower=c,
                upper=d,
                draws=draws,
                seed=seed,
            )
        )
    write("plural_effects", output)
    for r in output:
        print(r, flush=True)


if __name__ == "__main__":
    {"grade": grade, "effects": effects}[sys.argv[1]]()
