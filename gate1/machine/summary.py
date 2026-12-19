"""Reproduce the selection tables from aggregate per-document outcomes and frozen choices."""

import csv
from collections import Counter

import numpy as np
from common import OUTPUT, save_csv

from . import held, selection, writer
from .profiles import METRICS, NAMES, WEIGHTS

DRAWS = 10000
SEED = 649785
FAMILY = 2 * len(NAMES)
FAMILIES = writer.FAMILIES
TOP = (*writer.RULES, "best_fixed", "oracle")


def weights(groups, draws=DRAWS):
    groups = np.asarray(groups)
    rng = np.random.default_rng(SEED)
    w = np.zeros((draws, len(groups)))
    for group in dict.fromkeys(groups.tolist()):
        idx = np.flatnonzero(groups == group)
        w[:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=draws)
    return w / len(groups)


def data():
    keys = [f"test-{j:03d}" for j in range(135)]
    with held.TABLE.open(newline="") as stream:
        values = list(csv.DictReader(stream))
    ids = {(r["input"], r["candidate"]): r for r in values}
    assert len(values) == len(ids) == sum(len(writer.library(f)) for f in FAMILIES) * len(keys)
    cols = [k for k in values[0] if k not in ("input", "candidate", "sha256", "group")]
    groups = [ids[key, "ode-00-3"]["group"] for key in keys]
    arrays = {}
    for f in FAMILIES:
        options = writer.library(f)
        rows = [[ids[key, c.key] for c in options] for key in keys]
        assert all(r["group"] == groups[i] for i, row in enumerate(rows) for r in row)
        table = np.array([[[float(r[k]) for k in cols] for r in row] for row in rows])
        arrays[f] = {k: table[:, :, i] for i, k in enumerate(cols)}
        arrays[f]["loss"] = np.stack([arrays[f]["loss_" + k] for k in METRICS], axis=2) @ WEIGHTS.T
        assert np.isfinite(table).all()
    return arrays, groups


def indexing(candidates, selected):
    result = {name: selected[:, i] for i, name in enumerate(writer.RULES)}
    result["best_fixed"] = np.full(len(candidates), candidates.mean(axis=0).argmin(), int)
    result["oracle"] = candidates.argmin(axis=1)
    return result


def gather(a, idx):
    return a[np.arange(len(idx)), idx]


def contrast(joint, baselines, names, w):
    """Lower loss is better. Positive gain favors the joint policy."""
    z = 100 * (baselines - joint[:, None])
    gaps = z.mean(axis=0)
    k = gaps.argmin()
    boot = w @ z
    minima = boot.min(axis=1)
    low, high, adjlo, adjhi = np.quantile(
        minima, [0.025, 0.975, 0.025 / FAMILY, 1 - 0.025 / FAMILY]
    )
    # Simultaneous basic lower bounds for every competitor, without selecting a winner.
    adverse = (boot - gaps[None, :]).max(axis=1)
    lower = gaps.min() - np.quantile(adverse, 1 - 0.025 / FAMILY)
    point = gaps[k]
    return dict(
        rival=names[k],
        rivals=len(names),
        rival_pct=100 * baselines[:, k].mean(),
        joint_pct=100 * joint.mean(),
        gain_pp=point,
        lower=low,
        upper=high,
        adjusted_lower=adjlo,
        adjusted_upper=adjhi,
        all_rivals_lower=lower,
        draws_same=int((boot.argmin(axis=1) == k).sum()),
        pass_both=int(min(lower, adjlo) > 0),
    )


def contenders(f, risk, idx):
    labels = [c.key for c in writer.library(f)]
    extras = [gather(risk, idx[key]) for key in writer.RULES]
    return np.column_stack((risk, *extras)), labels + [f + "-" + key for key in writer.RULES]


def comparisons(a, choice, w):
    result = []
    for j, key in enumerate(NAMES):
        r = {f: a[f]["loss"][:, :, j] for f in FAMILIES}
        idx = {f: indexing(r[f], choice[f][:, j, :]) for f in FAMILIES}
        value = gather(r["ode"], idx["ode"]["joint"])
        static = []
        static_names = []
        for f in ("direct", "tree"):
            risks, labels = contenders(f, r[f], idx[f])
            static.append(risks)
            static_names.extend(labels)
        for label, table, names in [
            ("best_fixed_ode", r["ode"], [c.key for c in writer.library("ode")]),
            ("best_static", np.column_stack(static), static_names),
        ]:
            result.append(dict(use=key, comparison=label, **contrast(value, table, names, w)))
    return result


def ratios(row):
    s = {k: float(v.sum()) for k, v in row.items()}

    def pct(field, denom="questions"):
        return 100 * s[field] / s[denom] if s[denom] else ""

    stats = dict(
        docs=len(row["n"]),
        clauses=int(s["n"]),
        questions=int(s["questions"]),
        bytes=int(s["bytes"]),
        prefix_bytes=int(s["prefix_bytes"]),
        rrse_pct=100 * np.sqrt(s["sse"] / s["energy"]),
        fact_pct=pct("facts_correct", "n"),
        clause_pct=pct("clauses", "n"),
        word_pct=pct("matched", "occupied"),
        negatives=int(s["denied"]),
        negation_kept=int(s["denial_hits"]),
        negation_complete=int(s["denial_complete"]),
        negation_added=int(s["denial_add"]),
        correct=int(s["full_correct"]),
        strict=int(s["full_strict"]),
        answer_pct=pct("full_correct"),
        supported_pct=pct("full_strict"),
        response_pct=pct("full_answered"),
    )
    for mode in ("early", "prefix"):
        stats[mode + "_answer_pct"] = pct(mode + "_correct")
        stats[mode + "_supported_pct"] = pct(mode + "_strict")
        for key in ("fixed", "lost", "strict_fixed", "strict_lost"):
            stats[mode + "_" + key] = int(s[mode + "_" + key])
    for n in (48, 112, 224):
        stem = f"span{n}_"
        stats[stem + "aligned_pct"] = pct(stem + "matches", stem + "words")
        for k in ("exact", "verified", "eligible", "long_verified"):
            stats[stem + k] = int(s[stem + k])
    for k in ("encode_s", "solve_s", "read_s", "prefix_s"):
        stats[k.replace("_s", "_ms")] = 1000 * row[k].mean()
    return stats


def policy_rows(a, choice, groups):
    summary, counts, by_group, actions = [], [], [], []
    for f in FAMILIES:
        options = writer.library(f)
        matrix = a[f]
        for j, key in enumerate(NAMES):
            loss = matrix["loss"][:, :, j]
            selections = indexing(loss, choice[f][:, j, :])
            for rule, idx in selections.items():
                names = [options[i].key for i in idx]
                freq = Counter(names)
                row = {k: gather(vals, idx) for k, vals in matrix.items() if k != "loss"}
                meta = dict(use=key, family=f, policy=rule)
                risk = gather(loss, idx)
                summary.append(
                    dict(
                        **meta,
                        loss_pct=100 * risk.mean(),
                        distinct=len(freq),
                        changed_vs_purpose=int((idx != selections["purpose"]).sum()),
                        **ratios(row),
                    )
                )
                if rule == "joint":
                    for g in dict.fromkeys(groups):
                        take = np.array(groups) == g
                        by_group.append(
                            dict(
                                **meta,
                                group=g,
                                loss_pct=100 * risk[take].mean(),
                                **ratios({k: v[take] for k, v in row.items()}),
                            )
                        )
                    counts.extend(dict(**meta, key=c, count=n) for c, n in freq.most_common())
                    actions.append(
                        dict(**meta, **{k: 100 * row["loss_" + k].mean() for k in METRICS})
                    )
    return summary, counts, by_group, actions


def coverage(a):
    rows = []
    for f in FAMILIES:
        for i, c in enumerate(writer.library(f)):
            t = a[f]
            metrics = ratios({k: v[:, i] for k, v in t.items() if k != "loss"})
            rows.append(
                dict(
                    candidate=c.key,
                    **metrics,
                    **{p: 100 * t["loss"][:, i, j].mean() for j, p in enumerate(NAMES)},
                )
            )
    return rows


def main():
    held.sealed()
    choice = selection.selected()
    a, groups = data()
    w = weights(groups)
    outcomes = comparisons(a, choice, w)
    summary, counts, strata, actions = policy_rows(a, choice, groups)
    for name, rows in [
        ("comparisons", outcomes),
        ("summary", summary),
        ("candidates", coverage(a)),
        ("frequencies", counts),
        ("strata", strata),
        ("losses", actions),
    ]:
        save_csv(OUTPUT / f"machine-{name}.csv", rows)
    for row in outcomes:
        print(
            row["use"],
            row["comparison"],
            round(row["gain_pp"], 3),
            round(row["adjusted_lower"], 3),
            round(row["adjusted_upper"], 3),
            row["pass_both"],
        )


if __name__ == "__main__":
    main()
