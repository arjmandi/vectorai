"""Utility, elapsed-work proxies, paired uncertainty and comparisons of observation plans."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from src.consult import ASK, KINDS, RATES, additional, charges, stage0, stage1
from src.data import OUT, RESULTS

from .common import bootstrap, write
from .consult_fit import DECISION, RANKING, Data, models
from .reorder import read

TOLS = (0, 0.01)
LABELS = (
    "em",
    "f1",
    "hit",
    "grounded",
    "deep",
    "short",
    "full_tokens",
    "small_tokens",
    "price",
    "ask",
    "keep",
    "free",
)


def grid(data):
    for j in range(9):
        yield f"fixed_{j}", "fixed", dict(mode="fixed", id=j)
    for mode in KINDS:
        for index in range(len(RATES)):
            yield f"{mode}_{index}", mode, dict(mode=mode, rate=index)
    for fallback in (1, 2, 3):
        for penalty in (0.5, 1.0):
            s = data.z[:, 0, 3] - penalty * data.z[:, 0, 4]
            for j in range(1, 20):
                yield (
                    f"threshold_{fallback}_{penalty}_{j}",
                    "threshold",
                    dict(
                        mode="threshold",
                        id=fallback,
                        offer=True,
                        null=penalty,
                        limit=float(np.quantile(s, j / 20)),
                    ),
                )
    for fallback in (1, 2, 3, 5, 6):
        for j in range(1, 20):
            yield (
                f"early_{fallback}_{j}",
                "early",
                dict(
                    mode="threshold",
                    id=fallback,
                    offer=False,
                    limit=float(np.quantile(data.v.confidence, j / 20)),
                ),
            )


def replay(d, cfg, models):
    initial = stage0(d.v, cfg, models)
    subset = d.t.i[initial == ASK]
    final = initial.copy()
    if len(subset):
        final[subset] = stage1(d.v, subset, d.z[subset, 0], cfg, models)
    paid = charges(d.v, initial, final)
    mass = d.values[d.t.i, final]
    return np.column_stack([mass, paid, initial == ASK, final == 5, paid[:, :2].sum(1) == 0])


def summary(d, name, category, y):
    n = len(y)
    return dict(
        name=name,
        family=category,
        n=n,
        late_n=d.late.sum(),
        **dict(zip(LABELS, y.mean(0), strict=True)),
        late_f1=y[d.late, 1].mean(),
        late_hit=y[d.late, 2].mean(),
        hard_n=d.hard.sum(),
        hard_f1=y[d.hard, 1].mean(),
        hard_hit=y[d.hard, 2].mean(),
    )


def controls(d):
    t = d.t
    total = d.length.sum(1)
    n = np.full(d.n, 8)
    empty = np.zeros(d.n)
    yield (
        "reference",
        np.column_stack(
            [d.reference, n, empty, total, empty, (total + 176) / 180, empty, empty, empty]
        ),
    )
    cfg = json.loads((OUT / "lens.json").read_text())
    for name in ("direct_0.015", "mixed_0.015"):
        rule = cfg[name]
        y = read(t, d.anchor[:, :, 2], rule)
        skip = d.v.confidence >= rule["exit_at"]
        y[skip, :4] = d.pointer[skip]
        y[skip, 4:6] = 0
        charge = (y[:, 5] + 20 * y[:, 4] + 16 * (y[:, 4] > 0)) / 180
        yield name, np.column_stack([y[:, :5], empty, y[:, 5], empty, charge, empty, empty, skip])


def select(scan, family, tolerance, ref):
    base = scan[scan.family == family].copy()
    base["worse"] = np.minimum(base.f1 - ref["f1"], base.hit - ref["hit"])
    feasible = base[base.worse >= -tolerance]
    if not len(feasible):
        return base.sort_values(["worse", "price"], ascending=[False, True]).iloc[0], False
    return feasible.sort_values(["price", "worse"], ascending=[True, False]).iloc[0], True


def paired(d, values, names):
    contrasts = []
    for key in names:
        for base in ("reference", "direct_0.015", "fixed_5", "fixed_1"):
            if key == base:
                continue
            delta = values[key] - values[base]
            for part in ("all", "late"):
                sel = slice(None) if part == "all" else d.late
                for j in (1, 2, 8):
                    if j == 8 and part == "late":
                        continue
                    v = delta[sel, j]
                    est, lo, hi = bootstrap(v, d.t.cluster[sel])
                    contrasts.append(
                        dict(
                            name=key,
                            base=base,
                            subset=part,
                            metric=LABELS[j],
                            n=len(v),
                            est=est,
                            low=lo,
                            high=hi,
                        )
                    )
    return contrasts


def opportunity(d, values, cfg):
    """Distinguish a perfect forecaster of immediate actions from a learned opportunity to look."""
    result = []
    for j, rate in enumerate(RATES):
        merit = d.delta - rate * d.v.cost
        static = merit.mean(0)
        now = merit.max(1)
        # When all actual values are known the extra observation has no value.
        oracle = (d.delta[:, :6] - rate * additional(d.v.cost)).max(1) - rate * d.v.cost[:, 5]
        if (oracle > now + 1e-8).any():
            raise ArithmeticError("An informed policy should never need to buy information")
        series = {}
        for tag in KINDS:
            name = f"{tag}_{j}"
            assert cfg[name]["rate"] == j
            y = values[name]
            series[tag] = (
                y[:, 1] + 0.25 * y[:, 2] - d.pointer[:, 1] - 0.25 * d.pointer[:, 2] - rate * y[:, 8]
            )
            if (series[tag] > now + 1e-7).any():
                raise ArithmeticError("Uncharged observation")
        gains = series["option"] - series["direct"]
        est, low, high = bootstrap(gains, d.t.cluster)
        result.append(
            dict(
                rate=rate,
                static=static.max(),
                id=static.argmax(),
                perfect=now.mean(),
                **{key: a.mean() for key, a in series.items()},
                estimate=est,
                low=low,
                high=high,
            )
        )
    return result


def evaluate(split):
    d = Data(split).table(json.loads(RANKING.read_text()))
    m = models()
    if split == "check":
        specs = list(grid(d))
    else:
        stored = json.loads(DECISION.read_text())
        assert d.digest == stored["digest"]
        specs = stored["specs"]
    config = {name: cfg for name, _, cfg in specs}
    family = {name: kind for name, kind, _ in specs}
    values = dict(controls(d))
    catalog = [summary(d, name, "control", v) for name, v in values.items()]
    for name, category, cfg in specs:
        v = replay(d, cfg, m)
        values[name] = v
        catalog.append(summary(d, name, category, v))
    table = pd.DataFrame(catalog)
    ref = catalog[0]
    table["quality"] = np.minimum(table.f1 - ref["f1"], table.hit - ref["hit"])
    table.to_csv(RESULTS / f"consult_{split}_grid.csv", index=False)
    write(f"consult_{split}_value", opportunity(d, values, config))
    if split == "check":
        chosen = {}
        for category in sorted(set(family.values())):
            for tol in TOLS:
                row, eligible = select(table, category, tol, ref)
                chosen[f"{category}@{tol}"] = dict(key=row["name"], qualified=eligible)
        DECISION.write_text(
            json.dumps(dict(digest=d.digest, specs=specs, leaders=chosen), indent=2) + "\n"
        )
        print("decision file", hashlib.sha256(DECISION.read_bytes()).hexdigest())
    else:
        chosen = stored["leaders"]
    rows = []
    for label, item in chosen.items():
        name = item["key"]
        rows.append(
            dict(
                rule=label,
                check_qualified=item["qualified"],
                **table[table.name == name].iloc[0].to_dict(),
            )
        )
    for name in ["reference", "direct_0.015", "mixed_0.015", *(f"fixed_{i}" for i in range(9))]:
        rows.append(
            dict(rule=name, check_qualified="", **table[table.name == name].iloc[0].to_dict())
        )
    write(f"consult_{split}", rows)
    comp = list(dict.fromkeys(r["name"] for r in rows))
    write(f"consult_{split}_diff", paired(d, values, comp))
    np.savez_compressed(
        RESULTS / f"consult_{split}.npz",
        methods=np.asarray(comp),
        rows=d.t.rows,
        cluster=d.t.cluster,
        late=d.late,
        labels=LABELS,
        metrics=np.stack([values[k] for k in comp]).astype("f"),
    )
    print(
        pd.DataFrame(rows)[["rule", "name", "f1", "hit", "deep", "short", "price", "ask"]]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=("check", "test", "adv"))
    for split in p.parse_args().splits:
        evaluate(split)
