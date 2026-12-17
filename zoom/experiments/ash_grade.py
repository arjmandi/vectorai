"""Grade only sealed answers. Sum outcomes by article before resampling."""

import sys
from functools import lru_cache

import numpy as np

from src.ash import BASIC, HEAT
from src.pine_data import receipt
from src.rank_forecast import opening
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals
from src.yew import METHODS, SPLITS
from src.yew_record import available

from .ash_read import MOMENTS, PRIMARY, choose, file, modes, population
from .common import score, write


def sets(gold, order):
    check(
        gold.ndim == 2
        and gold.shape == order.shape
        and gold.shape[1] == 8
        and gold.dtype == bool
        and np.all(gold.sum(1) <= 1)
        and order.dtype.kind in "iu"
        and np.all(np.sort(order, axis=1) == np.arange(8))
    )
    return dict(
        given=gold.any(1),
        late=gold[:, 3:].any(1),
        hard=np.take_along_axis(gold, order, axis=1)[:, 3:].any(1),
    )


def scores(query, pages, raw, selected, groups, gold, teacher, assess):
    ix = np.arange(len(pages))
    check(
        raw.shape == (*pages.shape, 7)
        and selected.shape == (len(ix),)
        and np.all((0 <= selected) & (selected < 8))
        and np.isfinite(raw).all()
    )
    ab = raw[:, :, :2].astype(int)
    check(np.array_equal(raw[:, :, :2], ab))
    z = np.column_stack((pages[ix, selected], ab[ix, selected]))
    correct = gold[ix, selected]
    exact, f1 = np.array([assess(i, *r) for i, r in zip(query, z, strict=True)]).T
    same = np.all(z == teacher, axis=1)
    given = np.zeros(len(ix))
    i, j = np.nonzero(gold)
    given[i] = [assess(query[r], pages[r, c], *ab[r, c])[1] for r, c in zip(i, j, strict=True)]
    check(np.array_equal(given[correct], f1[correct]))
    return dict(
        n=np.ones(len(ix), int),
        **{"n_" + k: v.astype(int) for k, v in groups.items()},
        exact=exact.astype(int),
        f1=f1,
        source=correct,
        given=given,
        late=f1 * groups["late"],
        hard=f1 * groups["hard"],
        identical=same,
        supported=f1 * correct,
    )


def record(stage, j, state):
    row = receipt("ash_" + stage + "_reads")[j]
    path = file(stage, j)
    check(row["stage"] == stage and int(row["index"]) == j and row["sha256"] == digest(path))
    with np.load(path) as a:
        raw, q, v = a["raw"], a["choice"], a["diagnostic"]
    n = len(state.ids)
    m = len(modes(j))
    check(
        raw.shape == (m, n, 8, 7)
        and q.shape == (m, n)
        and v.shape == (m, n, len(MOMENTS))
        and np.isfinite(v).all()
        and np.all((v >= -1.0e-8) & (v <= 8.00000001))
    )
    check(
        all(
            np.array_equal(selected, choose(state.prior["prior"], z))
            for selected, z in zip(q, raw, strict=True)
        )
    )
    return raw, q, v


def articles(stage):
    data, query = population(stage)
    state = available(stage, data.docs, [data.queries[j] for j in query])
    gold = state.ids == data.labels[query, None]
    groups = sets(gold, opening(state.prior))
    ids, inv = np.unique(data.cluster[query], return_inverse=True)
    check(len(ids) >= 1 and (stage == "pilot" or len(ids) >= 30))

    @lru_cache(maxsize=131072)
    def assess(i, j, left, right):
        text = data.docs[j]
        check(0 <= left < right <= len(text))
        word = text[left:right]
        check(word and word == word.strip())
        return score(word, data.refs[i])

    rows = []
    for j, (reader, rate) in enumerate(METHODS):
        raw, q, v = record(stage, j, state)
        if j == 0:
            i = np.arange(len(query))
            teacher = np.column_stack((state.ids[i, q[0]], raw[0, i, q[0], :2]))
        for k, mode in enumerate(modes(j)):
            v0 = scores(query, state.ids, raw[k], q[k], groups, gold, teacher, assess)
            obs = {
                key: np.bincount(inv, weights=val, minlength=len(ids)) for key, val in v0.items()
            }
            obs.update(
                {
                    key: np.bincount(inv, weights=val, minlength=len(ids))
                    for key, val in zip(MOMENTS, v[k].T, strict=True)
                }
            )
            for pos in range(len(ids)):
                rows.append(
                    dict(
                        stage=stage,
                        index=j,
                        reader=reader,
                        rate=rate,
                        mode=mode,
                        article=pos,
                        **{name: float(a[pos]) for name, a in obs.items()},
                    )
                )
    assess.cache_clear()
    return rows


def select(rows):
    scores = {}
    for row in rows:
        if int(row["index"]) != PRIMARY:
            continue
        check(row["stage"] == "tune")
        key = row["mode"]
        if key not in scores:
            scores[key] = [0, 0.0]
        scores[key][0] += int(float(row["n"]))
        scores[key][1] += float(row["f1"])
    check(set(scores) == set(HEAT + BASIC) and {n for n, _ in scores.values()} == {2048})
    out = []
    for family, group in (("heat", HEAT), ("basic", BASIC)):
        best = max(group, key=lambda k: scores[k][1])
        for method in group:
            n, x = scores[method]
            out.append(
                dict(
                    family=family,
                    index=PRIMARY,
                    mode=method,
                    n=n,
                    score=x / n,
                    chosen=int(method == best),
                )
            )
    return out


def run(stage, verify):
    check(stage in (*SPLITS, "pilot"))
    check_seals("ASH-" + stage.upper(), "ASH-GRADE-CODE", "ASH-READ-CODE")
    if stage == "check":
        check_seals("ASH-CHOICE")
    rows = articles(stage)
    tables = {"ash_" + stage + "_books": rows}
    if stage == "tune":
        tables["ash_choice"] = select(rows)
        print([row for row in tables["ash_choice"] if row["chosen"]])
    for name, records in tables.items():
        if verify:
            check(receipt(name) == [{k: str(v) for k, v in row.items()} for row in records])
        else:
            write(name, records)
        print(name, len(records))


if __name__ == "__main__":
    check(len(sys.argv) == 3 and sys.argv[2] in ("grade", "verify"))
    run(sys.argv[1], sys.argv[2] == "verify")
