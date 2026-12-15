"""Paired comparisons of precisely aligned article populations at every resolution."""

import argparse

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .ladder_data import MAIN, NEW
from .ladder_views import LEVELS

METRICS = ("macro", *LEVELS)
EARLIER = (
    "old_local",
    "old_local_free",
    "old_strict",
    "old_free",
    "old_old",
    "old_old_free",
    "old_fold",
    "old_matched",
    "old_capped",
    "old_shuffled",
    "old_step",
    "old_greedy",
)
WORDS = ("word_strict", "word_guard", "word_same_free", "word_free", "word_flow", "word_cheap")
EDIT = (
    "edit_selected",
    "edit_direct",
    "edit_projection",
    "edit_field",
    "edit_state",
    "edit_raw",
    "edit_same_free",
    "edit_selected_free",
    "edit_direct_free",
    "edit_projection_free",
    "edit_best",
    "edit_compact",
    "quote_base_ascend",
    "quote_base_plan",
    "quote_base_free",
)
CHECKS = (*EARLIER, *WORDS, *EDIT, "edit_oracle", "edit_oracle_free")


def read(p, extra="", root="audit"):
    return pd.read_csv(
        RESULTS / f"ladder_{root}_{p.removeprefix('ladder_')}{extra}.csv", dtype={"id": str}
    )


def load(extra="", parts=NEW, root="audit"):
    return pd.concat([read(p, extra, root) for p in parts], ignore_index=True)


def comparison_list(names):
    pairs = []

    def add(a, seq):
        for b in seq:
            if a != b and a in names and b in names and (a, b) not in pairs:
                pairs.append((a, b))

    for key in ("edit_selected", "edit_projection", "word_strict", "word_guard", "edit_direct"):
        add(key, CHECKS)
    for a in ("edit_field", "edit_matched_limit", "edit_matched_weighted", "edit_projection"):
        add(
            a,
            [
                "edit_direct",
                "edit_raw",
                "edit_state",
                "edit_matched_average",
                "edit_matched_similar_avg",
                "edit_matched_endpoints",
                "edit_matched_one",
                "edit_matched_limit",
                "edit_matched_weighted",
            ],
        )
    add("edit_compact", ["edit_best", "edit_field", "edit_state", "edit_selected"])
    add("edit_oracle", ["edit_oracle_free", "edit_selected"])
    add("quote_base_ascend", ["quote_base_plan", "quote_base_free"])
    for family in ("common", "tuned"):
        for stem, bases in {
            "rich": [
                "soft",
                "context",
                "attention",
                "effect",
                "rich_hard",
                "rich_near",
                "rich_shap",
            ],
            "flow": ["rich", "pool", "scramble"],
            "pool": ["rich"],
            "soft": ["hard", "near", "shap"],
            "attention": ["context", "soft", "rich", "effect", "flow"],
        }.items():
            add(f"each_{stem}-{family}-plan", [f"each_{k}-{family}-plan" for k in bases])
        add(
            "each_attention-" + family + "-plan",
            ["each_attention-" + family + "-" + k for k in ("free", "ascend", "center", "descend")],
        )
    return pairs


def resample(ids, draws=5000, seed=182):
    n = len(ids)
    rng = np.random.default_rng(seed)
    if n == 0 or len(set(ids)) != n:
        raise ValueError("Check paper ids")
    return rng.multinomial(n, np.full(n, 1.0 / n), size=draws).astype("d") / n


def paired(values, group, pairs):
    allnames = sorted({k for p in pairs for k in p})
    base = values[values.method == allnames[0]].id.tolist()
    weights = resample(base)
    cube = {}
    for k in allnames:
        a = values[values.method == k].set_index("id")
        assert not a.index.duplicated().any() and set(a.index) == set(base)
        cube[k] = a.loc[base, list(METRICS)].values
    differences = np.stack([cube[a] - cube[b] for a, b in pairs], axis=1)
    if not np.isfinite(differences).all():
        raise ValueError("Nonfinite measurement")
    n, q, d = differences.shape
    samples = (weights @ differences.reshape(n, q * d)).reshape(len(weights), q, d)
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    mean = differences.mean(0)
    output = []
    for i, (a, b) in enumerate(pairs):
        row = dict(
            group=group,
            method=a,
            control=b,
            n=n,
            draws=len(weights),
            pass_all=int((mean[i, 1:] > 0).all() and lo[i, 0] > 0),
            positive_all=int((lo[i, 1:] > 0).all()),
        )
        for j, k in enumerate(METRICS):
            row[k] = mean[i, j]
            row[k + "_lo"] = lo[i, j]
            row[k + "_hi"] = hi[i, j]
        output.append(row)
    return output


def groups(data):
    main = data[data.part.isin(MAIN)]
    yield "main", main, True
    yield "transfer", data[data.part == NEW[-1]], True
    for p, s in main.groupby("part"):
        yield p, s, False
    for k, s in main.groupby("source"):
        yield k, s, True


def report(key="audit"):
    data = load(root=key)
    if key == "cosine":
        sources = load("_source")[["part", "id", "source"]]
        data = data.merge(sources, on=["part", "id"], how="left", validate="many_to_one")
    names = set(data.method)
    if len(data) != len(names) * 1220 or data.duplicated(["method", "id"]).any():
        raise ValueError("Missing or repeated article outputs")
    pairs = comparison_list(names)
    rows = []
    tests = []
    for label, subset, assess in groups(data):
        table = subset.drop(columns=["part", "source", "id", "index"], errors="ignore")
        summary = table.groupby("method").mean()
        count = table.groupby("method").size()
        assert len(summary) == len(names) and count.nunique() == 1
        for k, r in summary.iterrows():
            rows.append(dict(group=label, method=k, n=count[k], **r.to_dict()))
        if assess:
            tests.extend(paired(subset, label, pairs))
        if label in ("main", "transfer"):
            print(label, count.iloc[0], flush=True)
            print(
                summary.loc[[k for k in (*WORDS, *EDIT, *EARLIER) if k in names], list(METRICS)]
                .round(5)
                .to_string(),
                flush=True,
            )
    label = "ladder_test" if key == "audit" else "ladder_independent"
    write(label, rows)
    write(label + "_diff", tests)
    if key == "audit":
        secondary(data)


def secondary(data):
    cases = load("_source")
    p = load("_plan")
    f = load("_field")
    rows = []
    for scope, ids in [("main", MAIN), ("transfer", NEW[-1:])]:
        estimates = cases[cases.part.isin(ids)]
        for field in [c for c in estimates if c.startswith("append_")]:
            name = field[7:]
            s = data[(data.part.isin(ids)) & (data.method == name)].set_index("id")
            y = s.loc[estimates.id, "macro"].values - estimates[field].values
            lo, hi = np.quantile(resample(estimates.id) @ y, [0.025, 0.975])
            rows.append(
                dict(
                    group=scope,
                    method=name,
                    n=len(y),
                    source_order=s.macro.mean(),
                    opening_order=estimates[field].mean(),
                    gain=y.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    write("ladder_order", rows)
    cases["group"] = np.where(cases.part.isin(MAIN), "main", "transfer")
    cases.groupby("group").mean(numeric_only=True).reset_index().to_csv(
        RESULTS / "ladder_proposal.csv", index=False
    )
    p["group"] = np.where(p.part.isin(MAIN), "main", "transfer")
    q = p.groupby(["group", "model", "setting"])
    s = q.agg(
        n=("id", "size"),
        solves=("solves", "mean"),
        vertices=("vertices", "mean"),
        upper=("upper", "sum"),
        achieved=("value", "sum"),
        greedy=("ascend", "sum"),
        win=("seconds", "sum"),
    )
    s["ratio"] = s.achieved / s.upper
    s["first_ratio"] = s.greedy / s.upper
    s.reset_index().rename(columns={"win": "seconds"}).to_csv(
        RESULTS / "ladder_solver.csv", index=False
    )
    f["group"] = np.where(f.part.isin(MAIN), "main", "transfer")
    t = f.groupby(["group", "model", "factor", "level"]).agg(
        n=("id", "size"),
        vertices=("vertices", "sum"),
        edges=("edges", "sum"),
        noise=("noise", "sum"),
        cyclic=("cyclic", "sum"),
        remaining=("remaining", "sum"),
        residual=("residual", "max"),
        drift=("drift", "max"),
    )
    t["removed"] = t.cyclic / t.noise
    t.reset_index().to_csv(RESULTS / "ladder_cycles.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["audit", "cosine"])
    report(p.parse_args().stage)
