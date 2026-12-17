"""Grade the recorded words. Freeze all four choices before looking at a second queue."""

import sys
from functools import lru_cache

import numpy as np

from src.beacon_field import POWERS, SIZE
from src.pear import CONTROLS, FAMILIES, grid
from src.pear_budget import SCORES, assess, choose
from src.pine_data import receipt
from src.rank_forecast import opening
from src.rowan import check
from src.rowan_data import digest
from src.trail import verify_trace
from src.velocity_store import check_seals
from src.yew import METHODS
from src.yew_record import available

from .ash_grade import sets
from .ash_read import population
from .common import score, write
from .pear_read import BOX, policies


def audit(data, state, i):
    a = data["response"][i]
    trace, mask, code, charge, used = [
        data[k][i] for k in ("trace", "mask", "code", "charge", "used")
    ]
    verify_trace(trace, mask)
    n = len(state.ids)
    selected = a[:, 5]
    check(
        a.shape == (n, 6)
        and (a[:, 1] >= 0).all()
        and (a[:, 2] > a[:, 1]).all()
        and charge.shape == (n, 2)
        and (charge >= 0).all()
    )
    check(
        (selected >= 0).all()
        and (selected < 8).all()
        and np.array_equal(state.ids[np.arange(n), selected], a[:, 0])
    )
    check(
        np.array_equal(code // 2, selected)
        and np.all((code % 2 == 0) | ((POWERS[selected] & used) > 0))
        and np.all(used & mask == used)
    )
    check(
        np.array_equal(a[:, 3], SIZE[mask])
        and np.array_equal(
            (state.work.full().reshape(n, 8) * ((mask[:, None] & POWERS) > 0)).sum(1), a[:, 4]
        )
    )
    check(
        (charge[:, 0] <= a[:, 4] * 12).all()
        and ((charge[:, 0] == 0) == (a[:, 3] == 0)).all()
        and (charge[:, 1] <= 384 * charge[:, 0]).all()
    )
    counts = data["layouts"][i]
    check(counts.shape == (len(METHODS),) and counts.min() >= 0 and counts.sum() == a[:, 3].sum())
    return a, charge, counts, used, code


def grade(stage):
    rules = grid()
    idx = policies(stage)
    (log,) = receipt("pear_" + stage + "_reads")
    p = BOX / (stage + ".npz")
    check(digest(p) == log["sha256"] and log["stage"] == stage)
    with np.load(p) as f:
        data = dict(f)
    check(
        np.array_equal(data["indices"], idx)
        and data["charge"][:, :, 0].sum() == int(log["token_layers"])
    )
    task, query = population(stage)
    state = available(stage, task.docs, [task.queries[i] for i in query])
    gold = state.ids == task.labels[query, None]
    groups = sets(gold, opening(state.prior))
    ids, article = np.unique(task.cluster[query], return_inverse=True)
    check(stage == "pilot" or (len(ids) >= 30 and groups["late"].any() and groups["hard"].any()))

    @lru_cache(maxsize=131072)
    def assess_span(i, k, x, y):
        page = task.docs[k]
        check(0 <= x < y <= len(page) and page[x:y].strip() == page[x:y])
        return score(page[x:y], task.refs[i])

    rows = []
    tables = {}
    for i, seq in enumerate(idx):
        rule = rules[seq]
        a, cost, counts, used, code = audit(data, state, i)
        em, f1 = np.array(
            [assess_span(j, *entry) for j, entry in zip(query, a[:, :3], strict=True)]
        ).T
        correct = a[:, 0] == task.labels[query]
        totals = dict(
            n=np.ones(len(query)),
            n_late=groups["late"],
            n_hard=groups["hard"],
            exact=em,
            f1=f1,
            source=correct,
            late=f1 * groups["late"],
            hard=f1 * groups["hard"],
            token_layers=cost[:, 0],
            attention_pairs=cost[:, 1],
        )
        cluster = {
            k: np.bincount(article, weights=v, minlength=len(ids)) for k, v in totals.items()
        }
        tables[seq] = cluster
        s = {k: float(v.sum()) for k, v in cluster.items()}
        y = np.array([s[k] / max(1, s.get("n_" + k, s["n"])) for k in SCORES])
        if i == 0:
            baseline = y.copy()
            check(rule.kind == "eight" and np.all(a[:, 3] == 8))
        if rule.kind in CONTROLS or rule.kind == "fixed":
            check(counts[rule.index] == counts.sum())
        if seq == len(CONTROLS):
            check(rule.tag == "fixed0")
            full = s["token_layers"]
        loss = assess(y[None], baseline)[0]
        rows.append(
            dict(
                stage=stage,
                index=seq,
                policy=rule.tag,
                kind=rule.kind,
                n=len(query),
                n_late=int(s["n_late"]),
                n_hard=int(s["n_hard"]),
                articles=len(ids),
                exact=s["exact"] / len(query),
                **dict(zip(SCORES, y, strict=True)),
                shortfall=loss,
                meets=int(loss <= 1e-12),
                reads=int(counts.sum()),
                repairs=int(a[:, 3].sum() - SIZE[used].sum()),
                answers=int((code % 2).sum()),
                token_layers=int(s["token_layers"]),
                attention_pairs=int(s["attention_pairs"]),
                **{f"layout{j}": int(v) for j, v in enumerate(counts)},
            )
        )
    assess_span.cache_clear()
    for r in rows:
        r["fraction"] = r["token_layers"] / full
    out = {"pear_" + stage + "_scores": rows}
    if stage == "tune":
        ix = choose(rows)
        choices = [dict(family=k, **rows[i]) for k, i in zip(FAMILIES, ix, strict=True)]
        check(all(r["family"] == r["kind"] for r in choices))
        out["pear_choice"] = choices
        keep = set(range(len(CONTROLS) + len(METHODS))) | set(ix)
        print([(r["policy"], r["meets"], r["shortfall"], r["fraction"]) for r in choices])
    else:
        keep = set(idx)
    out["pear_" + stage + "_articles"] = [
        dict(stage=stage, index=seq, article=t, **{k: v[t] for k, v in tables[seq].items()})
        for seq in sorted(keep)
        for t in range(len(ids))
    ]
    return out


def run(stage, verify):
    check_seals(
        "PEAR-" + stage.upper(), "PEAR-READ-CODE", "PEAR-CORE", "PEAR-BUDGET", "PEAR-GRADE-CODE"
    )
    for name, rows in grade(stage).items():
        if verify:
            check(receipt(name) == [{k: str(v) for k, v in r.items()} for r in rows])
        else:
            write(name, rows)
        print(name, len(rows))


if __name__ == "__main__":
    run(sys.argv[1], {"verify": True, "grade": False}[sys.argv[2]])
