"""Score chosen openings and coarser replies, including branch payments."""

from dataclasses import replace

import numpy as np

from .beacon import require
from .beacon_field import PRICES, SIZE
from .beacon_stats import METRICS
from .lantern_stage import FAMILIES_ALL, calculate, prediction

PARTS = {1: "blank", 2: "bit", 3: "span", 5: "score", 15: "fine"}
EXTRAS = (
    "grounded",
    "grounded_delta",
    "first",
    "second",
    "extra",
    "first_tokens",
    "second_tokens",
    "rounds",
)
REFERENCES = (
    "subset_target",
    "source_target",
    "raw_target",
    "subset_at100",
    "source_at100",
    "raw_at100",
    "gap_locator",
    "gap_retrieval",
    "prefix5_target",
    "direct_target",
    "greedy_target",
)
COMPETITION = ("canopy_entropy_target", "canopy_shared_target", "canopy_entropy_at100")


def menu(rules):
    jobs = [(v.family + "_" + tag, v) for tag, v in rules]
    require(len(jobs) == len(set(k for k, _ in jobs)) == 180, "Missing policies")
    main = next(s for k, s in jobs if k == "winner_fine_target")
    require(not main.full, "No primary observation")
    jobs.extend(
        ("fixed_" + str(h), replace(main, family="winner_" + t).checked()) for h, t in PARTS.items()
    )
    return jobs


def testing():
    return [
        *(k + "_target" for k in FAMILIES_ALL),
        *(
            k + "_" + t
            for k in ("winner_fine", "source_fine", "raw_fine", "winner_rate", "source_rate")
            for t in ("at050", "at090", "at100")
        ),
        *("fixed_" + str(h) for h in PARTS),
        *REFERENCES,
        *COMPETITION,
        "retrieval_0",
        "retrieval_1",
        "retrieval_8",
        "locator_1",
        "learned_1",
    ]


def stage_features(fees, action):
    n = len(fees)
    total = SIZE[action.mask]
    if action.site is not None:
        i = np.flatnonzero(action.site < 8)
        prior = np.zeros(n)
        prior[i] = fees[i, action.site[i]]
    else:
        prior = fees[np.arange(n), 0] * 0.0
    return prior, total


def article_results(panel, name, ledger, action, first_tokens, fee):
    selected = ledger.choose(action.mask)
    if action.site is None:
        first_tokens = selected["tokens"]
        require(fee == 0, "One batch must need no preliminary lookup")
    else:
        require(first_tokens.sum() == fee, "Uncharged first pass")
    require(np.all(first_tokens <= selected["tokens"]), "Negative remaining bill")
    f = selected["f1"] * selected["source"]
    selected.update(
        grounded=f,
        grounded_delta=f - ledger.f1[:, -1] * ledger.source[:, -1],
        first=action.first,
        second=action.more,
        extra=action.more > 0,
        first_tokens=first_tokens,
        second_tokens=selected["tokens"] - first_tokens,
        rounds=(action.first > 0).astype(int) + (action.more > 0),
    )
    _, ids = np.unique(ledger.article, return_inverse=True)
    count = np.bincount(ids)
    data = dict(
        n=count,
        n_late=np.bincount(ids, weights=ledger.flags[:, 2]),
        n_hard=np.bincount(ids, weights=ledger.flags[:, 3]),
    )
    for key in (*METRICS, *EXTRAS):
        group = key.split("_")[0]
        if group in ("late", "hard"):
            vals = (
                selected["f1_delta" if key.endswith("delta") else "f1"]
                * ledger.flags[:, 2 if group == "late" else 3]
            )
        else:
            vals = selected[key]
        data[key] = np.bincount(ids, weights=vals)
    return [
        dict(panel=panel, method=name, article=j, **{k: float(v[j]) for k, v in data.items()})
        for j in range(len(count))
    ]


def summary(rows, entries):
    answer = []
    for row in rows:
        k = row["method"]
        data = [v for v in entries[k] if row["panel"] in (v["panel"], "pooled")]
        stats = {t: sum(v[t] for v in data) / row["n"] for t in EXTRAS}
        require(
            abs(stats["first"] + stats["second"] - row["reads"]) < 1e-10
            and abs(stats["first_tokens"] + stats["second_tokens"] - row["tokens"]) < 1e-10,
            "Unbalanced first stage",
        )
        answer.append(dict(row, **stats))
    return answer


def response_reliability(label, law, action):
    """Compare the predicted first-response distribution with observed paid outcomes."""
    first = action.site
    i = np.flatnonzero(first < 8)
    j = first[i]
    if len(i) == 0:
        return
    q = law.mixture()[i, j]
    z = action.signal[i]
    observed = z[:, None] == np.arange(law.states)
    chosen = q[np.arange(len(i)), z]
    brier = np.square(q - observed).sum(1).mean()
    log_loss = -np.log(np.maximum(1e-300, chosen)).mean()
    predicted = q.sum(0)
    actual = observed.sum(0)
    for state in range(law.states):
        yield dict(
            method=label,
            n=len(i),
            states=law.states,
            cell=state,
            predicted=predicted[state],
            actual=actual[state],
            brier=brier,
            log_loss=log_loss,
        )


def values(label, policy, est, law, action, ledger, paid_winner):
    """This diagnostic always uses the same primary premiums and price."""
    q = action.mask
    n = len(q)
    if action.site is None:
        expected = SIZE[q].astype(float)
        novel = 0
    else:
        first = action.site
        active = first < 8
        i = np.flatnonzero(active)
        j = first[i]
        posterior = law.mixture()[i, j]
        expected = np.zeros(n)
        expected[i] = 1 + (posterior * SIZE[action.plan[i]]).sum(1)
        novel = int((j != est.winner[i].argmax(1)).sum())
    w = (
        1
        + policy.late * (paid_winner >= 3)
        + policy.hard * (np.argsort(est.order, axis=1)[np.arange(n), paid_winner] >= 3)
    )
    agreement = ledger.equal[np.arange(n), q].astype(float) * w
    net = agreement - policy.price() * SIZE[q]
    field = est.field("winner", policy.late, policy.hard)
    area = law.risk(field.weights)
    primary = est.winner.argmax(1)
    return dict(
        method=label,
        states=law.states,
        n=n,
        predicted=action.value.mean(),
        expected_reads=expected.mean(),
        expected_weighted=(action.value + policy.price() * expected).mean(),
        actual=net.mean(),
        actual_reads=SIZE[q].mean(),
        actual_weighted=agreement.mean(),
        different_first=novel,
        mean_area=area.mean(),
        leading_area=area[np.arange(n), primary].mean(),
    )


def value_curve(est, tables, policy):
    """Return all prices, with checked monotonicity for each question rather than just on average."""
    n = len(est.pointer)
    field = est.field("winner", policy.late, policy.hard)
    result = {}
    for h, t in PARTS.items():
        law = prediction(est, tables, "winner_" + t)
        acc = np.zeros((len(PRICES), n))
        for start in range(0, n, 256):
            sl = slice(start, start + 256)
            tiny = replace(field, weights=field.weights[sl], fallback=field.fallback[sl])
            value, _, _ = calculate(law.cut(sl), tiny, PRICES)
            acc[:, sl] = value
        require(np.max(np.diff(acc, axis=0)) < 1e-11, "Value increased with the price")
        result[h] = acc
    for a, b in [(1, 2), (2, 5), (5, 15), (1, 3), (3, 15)]:
        require(np.min(result[b] - result[a]) >= -1e-11, "Refinement lowered model value")
    for j, t in enumerate(PRICES):
        for h, a in result.items():
            gain = a[j] - result[1][j]
            yield dict(
                price=t,
                step=j,
                states=h,
                n=n,
                mean=a[j].mean(),
                gain=gain.mean(),
                gained=int((gain > 1e-10).sum()),
                maximum=gain.max(),
            )


def compare(rows, old):
    aliases = {"winner_blank_": "subset_", "source_blank_": "source_", "raw_blank_": "raw_"}
    found = 0
    for row in rows:
        for name, base in aliases.items():
            if row["method"].startswith(name):
                origin = base + row["method"][len(name) :]
                ref = old[row["panel"], origin]
                for key in ref:
                    if key not in ("method", "panel"):
                        require(
                            abs(row[key] - float(ref[key])) < 1e-10,
                            "Old rule disagrees with new control",
                        )
                found += 1
    require(found == 18 * 4, "Not all no-response cases were checked")
    return found
