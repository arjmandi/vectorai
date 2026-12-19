"""Replay each arrival with a paid callback and compute paired fixed-parameter comparisons."""

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np

from .beacon import require
from .beacon_field import SIZE
from .beacon_stats import METRICS
from .lantern_grade import COMPETITION, REFERENCES
from .lantern_search import Gate
from .lantern_stage import calculate, two_batches
from .trail import EXACT, PERFECT, PRIOR, WEIGHT
from .trail_policy import FAMILIES, execute

PARENT = (
    "winner_fine_target",
    "winner_bit_target",
    "winner_score_target",
    "winner_rate_target",
    "source_fine_target",
    "source_score_target",
    "source_force_target",
    "winner_fine_at100",
)
FIXED = ("one", "two", "exact", "rank", "weight", "now2", "oracle")
EXTRAS = ("grounded", "grounded_delta", "rounds", "visits", "empty", "next_round")
BASES = ("retrieval_0", "retrieval_1", "retrieval_8", "locator_1", "learned_1")


def queue():
    return [
        *(k + "_target" for k in FAMILIES),
        *(
            name + "_" + kind + "_" + cap
            for name in ("winner", "source")
            for kind in ("exact", "rank", "paid", "first", "now15", "start15", "oracle")
            for cap in ("at050", "at090", "at100")
        ),
        *("fixed_" + v for v in FIXED),
        *PARENT,
        *REFERENCES,
        *COMPETITION,
        *BASES,
    ]


def jobs(rules):
    result = {v.family + "_" + tag: v for tag, v in rules}
    require(len(result) == 144, "Lost choices")
    primary = result["winner_exact_target"]
    require(not primary.full, "No primary price")
    for option in FIXED:
        result["fixed_" + option] = replace(
            primary, family="winner_" + ("exact" if option in ("one", "two") else option)
        ).checked()
    return result


@dataclass(frozen=True)
class Decision:
    mask: np.ndarray
    trace: np.ndarray | None
    visits: np.ndarray
    rounds: np.ndarray
    value: np.ndarray | None
    expected: np.ndarray | None
    billed: np.ndarray | None
    ideal: bool


def select(y, est, models, raw, label, choice, disclosure=None):
    n = len(est.pointer)
    zeros = np.zeros(n, dtype=int)
    require(choice.ideal == (disclosure is not None), "Unapproved disclosure")
    if label in ("fixed_one", "fixed_two"):
        price = choice.price()
        field = est.field("winner", choice.late, choice.hard)
        if label == "fixed_one":
            m = field.buy(price).astype(np.uint8)
            return Decision(
                m, None, zeros, (m > 0).astype(int), field.value(m, price), SIZE[m], None, False
            )
        law = models["winner", 2]
        value, first, branch = calculate(law, field, [price])
        gate = Gate(raw)
        action = two_batches(y, value[0], first[0], branch[0], gate)
        gate.check(action)
        i = np.flatnonzero(action.site < 8)
        q = law.mixture()[i, action.site[i]]
        expected = np.zeros(n)
        expected[i] = 1 + (q * SIZE[action.plan[i]]).sum(1)
        return Decision(
            action.mask,
            None,
            zeros,
            action.first + (action.more > 0),
            action.value,
            expected,
            None,
            False,
        )
    m, mark = execute(y, raw, est, models, choice, disclosure)
    if mark is None:
        return Decision(m, None, zeros, np.ones(n, int), None, None, None, choice.ideal)
    exact = FAMILIES[choice.family][1] in (EXACT, PERFECT, PRIOR, WEIGHT)
    return Decision(
        m,
        mark.trace,
        mark.visits,
        SIZE[m],
        mark.value if exact else None,
        mark.expected if exact else None,
        mark.billed,
        choice.ideal,
    )


def receipt(label, d):
    require(
        d.mask.dtype == np.uint8
        and np.all(d.rounds <= SIZE[d.mask])
        and np.all((d.rounds == 0) == (d.mask == 0))
        and np.all(d.visits <= 9840),
        "Inconsistent receipts",
    )
    return dict(
        method=label,
        n=len(d.mask),
        privileged=int(d.ideal),
        reads=int(SIZE[d.mask].sum()),
        rounds=int(d.rounds.sum()),
        visits=int(d.visits.sum()),
        largest=int(d.visits.max()),
        mask_sha=sha256(d.mask.tobytes()).hexdigest(),
        order_sha="" if d.trace is None else sha256(d.trace.astype("<u4").tobytes()).hexdigest(),
    )


def check_dominance(tests):
    values = {k: tests["fixed_" + k].value for k in FIXED}
    for low, h in [
        ("one", "two"),
        ("two", "exact"),
        ("rank", "exact"),
        ("weight", "exact"),
        ("exact", "oracle"),
    ]:
        require(np.min(values[h] - values[low]) >= -2e-10, "Incorrect optimal values " + h)
    for k in tests:
        trace = tests[k]
        if trace.expected is not None:
            require(
                np.min(trace.expected) >= -1e-10 and np.max(trace.expected) <= 8 + 1e-10,
                "Invalid expected cost",
            )
    require(
        np.array_equal(tests["fixed_exact"].mask, tests["winner_exact_target"].mask),
        "Changed primary",
    )


def precommit(y, est, models, raw, settings):
    ordinary = {k: select(y, est, models, raw, k, s) for k, s in settings.items() if not s.ideal}
    require(not any(v.ideal for v in ordinary.values()), "Privileged ordinary controller")
    return ordinary


def diagnostics(y, est, models, raw, settings, truth, ordinary):
    require(
        not set(ordinary).intersection({k for k, s in settings.items() if s.ideal}),
        "Already used privileged information",
    )
    using = dict(ordinary)
    for k, s in settings.items():
        if s.ideal:
            using[k] = select(y, est, models, raw, k, s, truth[FAMILIES[s.family][0]])
    check_dominance(using)
    return using


def totals(panel, label, ledger, decision):
    row = ledger.choose(decision.mask)
    if decision.billed is not None:
        require(np.array_equal(decision.billed, row["tokens"]), "Uncharged observations")
    f = row["source"] * row["f1"]
    row.update(
        grounded=f,
        grounded_delta=f - ledger.source[:, -1] * ledger.f1[:, -1],
        rounds=decision.rounds,
        visits=decision.visits,
        empty=decision.mask == 0,
        next_round=decision.rounds > 1,
    )
    _, ids = np.unique(ledger.article, return_inverse=True)
    table = dict(
        n=np.bincount(ids),
        n_late=np.bincount(ids, weights=ledger.flags[:, 2]),
        n_hard=np.bincount(ids, weights=ledger.flags[:, 3]),
    )
    for key in (*METRICS, *EXTRAS):
        group = key.split("_")[0]
        if group in ("late", "hard"):
            vals = (
                row["f1_delta" if key.endswith("delta") else "f1"]
                * ledger.flags[:, 2 if group == "late" else 3]
            )
        else:
            vals = row[key]
        table[key] = np.bincount(ids, weights=vals)
    return [
        dict(method=label, panel=panel, article=j, **{k: float(v[j]) for k, v in table.items()})
        for j in range(len(table["n"]))
    ]


def extra(rows, entries, settings):
    for row in rows:
        k = row["method"]
        data = [r for r in entries[k] if row["panel"] in (r["panel"], "pooled")]
        stats = {t: sum(v[t] for v in data) / row["n"] for t in EXTRAS}
        require(
            stats["rounds"] <= row["reads"] + 1e-12 and stats["empty"] == row["buy0"] / row["n"],
            "Inconsistent round count",
        )
        yield dict(row, **stats, privileged=int(settings[k].ideal))


def fixed(panel, ledger, est, winner, settings, actions):
    baseline = actions["fixed_one"]
    main = actions["fixed_exact"]
    for tag in FIXED:
        d = actions["fixed_" + tag]
        s = settings["fixed_" + tag]
        p = s.price()
        w = (
            1
            + s.late * (winner >= 3)
            + s.hard * (np.argsort(est.order, axis=1)[np.arange(ledger.n), winner] >= 3)
        )
        score = ledger.equal[np.arange(ledger.n), d.mask] * w
        cost = SIZE[d.mask]
        yield dict(
            panel=panel,
            method=tag,
            n=ledger.n,
            ideal=int(d.ideal),
            net=None if d.value is None else d.value.mean(),
            expected=None if d.expected is None else d.expected.mean(),
            gain=None if d.value is None else (d.value - baseline.value).mean(),
            predicted_better=None
            if d.value is None
            else int((d.value > baseline.value + 1e-10).sum()),
            realized=(score - p * cost).mean(),
            weighted=score.mean(),
            reads=cost.mean(),
            changes=int((d.mask != main.mask).sum()),
            rounds=d.rounds.mean(),
            visits=d.visits.mean(),
            p95_states=np.quantile(d.visits, 0.95),
            maximum=int(d.visits.max()),
        )
