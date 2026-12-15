"""Lock terminal decisions using check. Preserve all prior calls and charge every observation."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.radius_buy import SCORES
from src.rival_field import estimates
from src.rivals import Last

from .common import write
from .radius_prices import Data
from .radius_select import selected as predefined
from .rivals_fit import LAWS, PREDICTORS, SAVE, restore

PRIMARY = "admit_core_admission"
DIRECT = "fixed_admission"
SAME = "admit_core_admission_use_full"
ARMS = (
    PRIMARY,
    DIRECT,
    SAME,
    "buy_protected",
    "buy_admit_protected",
    "full_protected",
    "buy_ordinary",
    "credit_core_credit",
)
EFFECTS = ("em", "f1", "hit", "supported", "match", "late", "hard")
LOCK = OUT / "rivals.json"


def audit(book, purchase, cfg, baseline, models, centers):
    t, c = book.calls, book.c
    pos, width, w, old, *parts = purchase.astype("i").T
    buy = np.column_stack(parts)
    fees = np.zeros_like(c.costs, dtype="i")

    def read(i, j, u):
        item = t.raw[i, j, u - 1]
        np.add.at(fees, (i, j, u - 1), item[:, 6].astype("i"))
        return item[:, :5]

    last = Last.acquire(t.a, w, buy, read)
    if np.count_nonzero(fees) != (w > 0).sum() + (buy > 0).sum():
        raise ValueError("Missing or repeated charge")
    assert np.count_nonzero(fees) == round(baseline.calls * c.n)
    assert fees.sum() == round(baseline.tokens * c.n)
    for group in book.groups:
        assert fees[group].sum() <= len(group) * cfg.cap
    chosen, _, allowed = estimates(last, book.models, models, centers)
    valid, rank, level, reply = last.choices()
    row = c.r
    original = "raw_" + cfg.score
    np.testing.assert_array_equal(chosen[original], np.where(old, 0, pos + 1))
    np.testing.assert_array_equal(rank[row, chosen[original]], pos)
    np.testing.assert_array_equal(level[row, chosen[original]], width)
    goal = (rank == book.ref[:, None]) & (reply[:, :, :2] == book.span[:, None]).all(2)
    kept = (goal & valid).any(1)
    np.testing.assert_array_equal(kept, (goal & allowed).any(1))
    assert kept.sum() == baseline.acquired
    outputs = {}
    decoded = {}
    for key, idx in chosen.items():
        assert valid[row, idx].all()
        picked = rank[row, idx]
        size = level[row, idx]
        decisions = np.column_stack([picked, reply[row, idx, :2]])
        rate = book.outcomes(picked[:, None], size[:, None])[:, 0]
        np.testing.assert_array_equal(rate[:, 4], goal[row, idx])
        outputs[key] = rate
        decoded[key] = decisions
    assert outputs[original][:, 4].sum() == baseline.delivered

    def rows():
        for key in chosen:
            raw = "raw_" + key.removeprefix("raw_")
            a, prev = outputs[key], outputs[original]
            f1, hit, hard, late = book.means(a[:, None])[0]
            removed = (decoded[key] != decoded[raw]).any(1)
            changed = (decoded[key] != decoded[original]).any(1)
            yield dict(
                rule=key,
                original=original,
                n=c.n,
                acquired=kept.sum(),
                calls=np.count_nonzero(fees),
                tokens=fees.sum(),
                blocked=(valid & ~allowed).sum(),
                screen_effect=removed.sum(),
                screen_plus=(a[:, 4] > outputs[raw][:, 4]).sum(),
                screen_minus=(a[:, 4] < outputs[raw][:, 4]).sum(),
                changed=changed.sum(),
                delivered=int(a[:, 4].sum()),
                lost=int(kept.sum() - a[:, 4].sum()),
                win=(a[:, 4] > prev[:, 4]).sum(),
                loss=(a[:, 4] < prev[:, 4]).sum(),
                helped=(a[:, 1] > prev[:, 1]).sum(),
                hurt=(a[:, 1] < prev[:, 1]).sum(),
                match=a[:, 4].mean(),
                f1=f1,
                em=a[:, 0].mean(),
                hit=hit,
                supported=a[:, 3].mean(),
                late=late,
                hard=hard,
                utility=f1 + 0.25 * hit,
                balanced=0.6 * f1 + 0.2 * (hard + late),
                worst=(np.array([f1, hit, hard, late]) - book.level).min(),
            )

    return list(rows()), outputs, chosen


def pick(group, human=False):
    by = ["delivered", "f1", "hit"]
    if human:
        if (group.worst >= -0.01).any():
            group = group[group.worst >= -0.01]
        by = ["balanced", "utility"]
    return (
        group.sort_values([*by, "rule"], ascending=[False] * len(by) + [True], kind="stable")
        .iloc[0]
        .rule
    )


def select(table):
    choice = {}
    for arm in ARMS:
        df = table.loc[table.arm == arm]
        origin = df.original.unique()
        assert len(origin) == 1
        old = df.rule.str.removeprefix("raw_").isin([*SCORES, "latest"])
        choices = {"original": origin[0]}
        for k, g in (("old", df[old]), ("new", df[~old]), ("all", df)):
            choices[k] = pick(g)
            choices[k + "_human"] = pick(g, True)
        choice[arm] = choices
    return choice


def resample(t, count=5000, seed=6841):
    _, index = np.unique(t.cluster, return_inverse=True)
    m = index.max() + 1
    w = np.vstack(
        [np.ones(m), np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), count)]
    )
    totals = np.zeros((m, 3))
    np.add.at(totals, index, np.column_stack([np.ones(len(index)), t.late, t.hard]))
    sizes = (w @ totals)[:, [0] * 5 + [1, 2]]

    def draw(a):
        state = np.column_stack([a, a[:, 1] * t.late, a[:, 1] * t.hard])
        aggregate = np.zeros((m, 7))
        np.add.at(aggregate, index, state)
        return np.divide(w @ aggregate, sizes, out=np.full_like(sizes, np.nan), where=sizes > 0)

    return draw


def comparisons():
    yield "law", PRIMARY, "field16", PRIMARY, "copy", True
    yield "both", PRIMARY, "new", DIRECT, "all", True
    yield "all", PRIMARY, "all", DIRECT, "all", False
    yield "opener", PRIMARY, "new", SAME, "all", False
    yield "same_old", PRIMARY, "original", SAME, "original", False
    yield "floor", PRIMARY, "all_human", DIRECT, "all_human", False
    yield "protection", "buy_protected", "all_human", "full_protected", "all_human", False
    for arm in ARMS:
        for a, b in (
            ("new", "old"),
            ("all", "original"),
            ("all_human", "original"),
            ("new_human", "old_human"),
            ("others", "solo"),
            ("others_grade", "solo_grade"),
            ("field16", "others"),
            ("field16", "eligible"),
            ("field16", "separate"),
            ("field16", "field1"),
            ("field16", "field2"),
            ("field16", "field4"),
            ("field16", "field8"),
            ("copy", "raw_copy"),
            ("field16", "raw_field16"),
            ("latest", "raw_latest"),
        ):
            yield a + "_vs_" + b, arm, a, arm, b, False


def contrasts(book, cache, chosen, count=5000):
    draw = resample(book.calls, count)
    pool = {}

    def fetch(arm, name):
        key = chosen[arm].get(name, name)
        if (arm, key) not in pool:
            pool[arm, key] = draw(cache[arm][key])
        return key, pool[arm, key]

    for label, arm, a, other, b, primary in comparisons():
        key, x = fetch(arm, a)
        key2, y = fetch(other, b)
        diff = x - y
        lo2, lo, hi, hi2 = np.nanquantile(diff[1:], [0.0125, 0.025, 0.975, 0.9875], axis=0)
        for k, field in enumerate(EFFECTS):
            yield dict(
                comparison=label,
                arm=arm,
                method=key,
                reference=other,
                control=key2,
                adjusted=primary and field == "match",
                metric=field,
                estimate=x[0, k],
                base=y[0, k],
                change=diff[0, k],
                low=lo[k],
                high=hi[k],
                low2=lo2[k],
                high2=hi2[k],
                valid=np.isfinite(diff[1:, k]).sum(),
            )


def run(split):
    if split not in ("check", "test", "adv"):
        raise ValueError(split)
    chosen = None if split == "check" else json.loads(LOCK.read_bytes())
    book = Data(split)
    roles, cfg = predefined()
    baseline = pd.read_csv(RESULTS / f"radius_{split}.csv").set_index("role")
    models = {k: restore(k) for k in (*LAWS, *PREDICTORS)}
    centers = {k: np.load(SAVE / (k + ".npy")) for k in LAWS}
    rows, cache, log = [], {}, {}
    clock = time.perf_counter()
    with np.load(RESULTS / f"radius_choices_{split}.npz") as f:
        for arm in ARMS:
            key = roles[arm]
            data, cache[arm], choices = audit(
                book, f[key], cfg[key], baseline.loc[arm], models, centers
            )
            for record in data:
                rows.append(dict(arm=arm, policy=key, **record))
            log[arm] = np.column_stack(list(choices.values())).astype("u1")
            if "methods" in log:
                np.testing.assert_array_equal(log["methods"], list(choices))
            log["methods"] = np.array(list(choices))
            print(split, arm, len(data), round(time.perf_counter() - clock, 2), flush=True)
    if split == "check":
        chosen = select(pd.DataFrame(rows))
        LOCK.write_text(json.dumps(chosen, indent=2, sort_keys=True) + "\n")
    best = [
        dict(choice=name, **row)
        for row in rows
        for name, method in chosen[row["arm"]].items()
        if row["rule"] == method
    ]
    assert len(best) == 7 * len(ARMS)
    assert all(r["screen_minus"] == 0 for r in rows if r["rule"] == "copy" and r["blocked"] == 0)
    write("rivals_" + split, rows)
    write("rivals_choices_" + split, best)
    write("rivals_diff_" + split, list(contrasts(book, cache, chosen)))
    np.savez_compressed(RESULTS / f"rivals_indices_{split}.npz", **log)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)
