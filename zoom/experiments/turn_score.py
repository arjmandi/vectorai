"""Answer grading, intermediate stopping and paired turn-level metering."""

import argparse
import hashlib
import re

import numpy as np
import orjson
import pandas as pd

from src.data import RESULTS, key
from src.frontier import upper
from src.turns import COSTS, SINGLE

from .common import score, write
from .hop_data import chapter
from .turn_inputs import ROOT, answers

GRADES = ("f1", "em", "joint", "abstain", "complete", "fraction", "length", "words")
BILL = ("prefill", "generated", "seconds", "first", "prepare")
FACTORS = ("prefill", "seconds", "warm", "cold")


def unknown(text):
    return not text.strip() or bool(
        re.match(
            r"^(?:(?:the )?answer\s*(?:is|:)\s*)?(?:unknown\b|insufficient\b|i (?:do not|don't) know\b)",
            text.strip().lstrip("*'\"").lower(),
        )
    )


def audit(tag):
    a = pd.read_csv(RESULTS / ("turn_" + tag + "_inputs.csv"))
    gold = answers()
    questions = {j: chapter(j)["questions"] for j in a.book.unique()}
    data = orjson.loads((ROOT / (tag + "-outputs.json")).read_bytes())
    original = (ROOT / (tag + "-inputs.json")).read_bytes()
    if data["digest"] != hashlib.sha256(original).hexdigest():
        raise ValueError("Unmatched prompts")
    got = []
    for req, out in zip(orjson.loads(original), data["records"], strict=True):
        assert req["item"] == out["item"]
        assert out["seconds"] >= sum(v["seconds"] for v in out["results"]) - 1e-5
        for obs in out["results"]:
            if obs["kept"]:
                assert obs["offset"] - obs["dropped"] == obs["kept"]
            assert (
                0 < obs["generated"] <= 80 and 0 <= obs["prepare"] <= obs["first"] <= obs["seconds"]
            )
            got.append(dict(item=out["item"], **obs))
    d = pd.DataFrame(got)
    cols = ["item", "role", "level", "tokens", "kept", "prefill"]
    m = a.merge(d, on=cols, how="outer", validate="one_to_one", indicator=True)
    assert (m._merge == "both").all()
    costs = pd.read_csv(
        RESULTS / ("race_live_" + ("pilot" if tag.startswith("pilot") else "test") + "_books.csv")
    )
    plan = (
        pd.read_csv(
            RESULTS
            / ("race_live_" + ("pilot" if tag.startswith("pilot") else "test") + "_plan.csv")
        )
        .set_index("role")
        .method
    )
    prices = costs[(costs["mode"] == "single") & (costs.subset == "primary")].set_index(
        ["book", "method"]
    )
    values = []
    for row in m.itertuples(index=False):
        actual = row.text.strip()
        q = questions[row.book][row.index]
        abstain = unknown(actual)
        em, f1 = (0, 0.0) if abstain else score(actual, [gold[q]])
        reader = row.role if row.role in SINGLE else "cap4"
        c = prices.loc[(row.book, plan[reader])]
        charged = row.role not in ("memory", "gold")
        values.append(
            dict(
                abstain=int(abstain),
                em=em,
                f1=f1,
                joint=f1 * row.complete,
                length=len(actual.split()),
                answer=key(actual),
                read=c.warm / c.n if charged else 0.0,
                initial=c.total / c.n if charged else 0.0,
                limited=int(row.generated >= 80),
            )
        )
    m = pd.concat([m.drop(columns=["text", "_merge"]), pd.DataFrame(values)], axis=1)
    assert not m.isna().any().any()
    return m


def decisions(a):
    rows = []
    for item, d in a.groupby("item"):
        z = d.iloc[0]
        base = dict(item=item, book=z.book, wave=z.wave, hop=z.hop)

        def plan(name, run, k, trace, blind=False, b=base):
            last = run.iloc[k]
            chosen = run.iloc[trace]
            fees = chosen[list(BILL)].sum().to_dict()
            if blind:
                fees = {key: np.nan for key in fees}
            rows.append(
                dict(
                    **b,
                    method=name,
                    turns=len(trace),
                    level=k,
                    answer=last.answer,
                    **{v: last[v] for v in GRADES},
                    **fees,
                    warm=last.read + fees["seconds"],
                    cold=last.initial + fees["seconds"],
                )
            )

        for role, segment in d.groupby("role"):
            run = segment.sort_values("level").reset_index(drop=True)
            if role in (*SINGLE, "memory", "gold"):
                assert len(run) == 1
                plan(role, run, 0, [0])
                continue
            assert np.array_equal(run.level, np.arange(4))
            if role == "cold":
                for i, cap in enumerate(COSTS):
                    plan("direct" + str(cap), run, i, [i])
            if role == "progress":
                for i, cap in enumerate(COSTS):
                    plan("step" + str(cap), run, i, list(range(i + 1)))
                first = next((k for k in range(4) if not run.abstain[k]), 3)
                plan("stop", run, first, list(range(first + 1)))
                skip = 3 if run.abstain[0] else 0
                plan("jump", run, skip, [0, 3] if skip else [0], True)
                best = int(run.f1.argmax())
                plan("oracle", run, best, list(range(best + 1)))
            plan(role, run, 3, [0, 1, 2, 3])
    return pd.DataFrame(rows)


def shifts(a):
    primary = a[a.role == "progress"].set_index(["item", "level"]).sort_index()
    out = []
    for role in ("progress", "cold", "source"):
        alt = a[a.role == role].set_index(["item", "level"]).sort_index()
        for level in sorted(set(alt.index.get_level_values("level"))):
            if role == "progress" and level == 0:
                continue
            current = alt.xs(level, level="level")
            for ref in (
                [0, level - 1]
                if role == "progress" and level > 1
                else ([0] if role == "progress" else [level])
            ):
                earlier = primary.xs(ref, level="level").loc[current.index]
                if role == "cold":
                    assert (earlier.fingerprint == current.fingerprint).all()
                if role == "progress":
                    assert (current.fraction >= earlier.fraction).all()
                diff = current.f1 - earlier.f1
                out.append(
                    dict(
                        role=role,
                        level=level,
                        ref=ref,
                        n=len(diff),
                        changed=int((current.answer != earlier.answer).sum()),
                        prompts=int((current.fingerprint != earlier.fingerprint).sum()),
                        better=int((diff > 0).sum()),
                        worse=int((diff < 0).sum()),
                        lost_exact=int(((earlier.em == 1) & (current.em == 0)).sum()),
                        gained_exact=int(((earlier.em == 0) & (current.em == 1)).sum()),
                        more_support=int((current.complete > earlier.complete).sum()),
                        difference=diff.mean(),
                    )
                )
    return out


def brief(rows):
    keys = ["turns", "level", *GRADES, *BILL, "warm", "cold"]
    out = []
    for band, mask in [
        ("all", rows.hop > 0),
        ("low", rows.hop <= 2),
        ("high", rows.hop >= 3),
        *((f"hop{i}", rows.hop == i) for i in range(1, 5)),
    ]:
        for role, d in rows[mask].groupby("method"):
            vals = d[keys].mean().to_dict()
            out.append(dict(group=band, method=role, n=len(d), titles=d.book.nunique(), **vals))
    return out


def compare(rows):
    counts = rows.groupby("method").size()
    same = counts[counts == counts.max()].index
    anchor = rows[rows.method.isin(same)]
    book = anchor.groupby(["book", "method"])[[*GRADES, *FACTORS]].mean()
    names = list(same)
    n = anchor.book.nunique()
    m = len(names)
    pts = np.random.default_rng(86463).integers(n, size=(10000, n))
    mult = np.zeros((10001, n))
    mult[0] = 1.0
    np.add.at(mult, (np.arange(10000)[:, None] + 1, pts), 1.0)

    def measures(metric):
        tab = book[metric].unstack("method").reindex(columns=names)
        return mult @ tab.to_numpy() / n

    def ci(a):
        return dict(value=a[0], lo=np.quantile(a[1:], 0.025), hi=np.quantile(a[1:], 0.975))

    assert m > 2 and n in (1, 19)
    results = []
    for metric in (*GRADES, *FACTORS):
        A = measures(metric)
        for i, k in enumerate(names):
            if k not in (
                "progress",
                "step1536",
                "stop",
                "jump",
                "oracle",
                "cap4",
                "fixed96",
                "large",
                "direct1536",
                "direct1024",
            ):
                continue
            for j, b in enumerate(names):
                if i == j:
                    continue
                op = metric in FACTORS
                if op and "jump" in (k, b):
                    continue
                a = A[:, j] / A[:, i] if op else A[:, i] - A[:, j]
                results.append(
                    dict(
                        method=k,
                        base=b,
                        n=int(counts[k]),
                        metric=metric,
                        unit="factor" if op else "difference",
                        **ci(a),
                    )
                )
    frontier = []
    if "direct256" in names:
        for compare_set, fixed in (
            ("locked", ["direct" + str(b) for b in COSTS]),
            ("all", ["direct" + str(b) for b in COSTS] + list(SINGLE)),
        ):
            fixed = [*fixed, "step256"]
            idx = [names.index(a) for a in fixed]
            for metric in ("f1", "joint", "em"):
                values = measures(metric)
                for unit in FACTORS:
                    cost = measures(unit)
                    focus = names.index("stop")
                    x = cost[:, focus]
                    fallback = cost[:, idx].min(1)
                    # A measured fast first call may be cheaper than the duplicate
                    # cold first call. Both issue identical initial prompts.
                    if np.any(x < fallback):
                        raise ArithmeticError("Unattainable fixed allowance")
                    rival = upper(cost[:, idx], values[:, idx], x[:, None])
                    result = values[:, focus] - rival.value[:, 0]
                    frontier.append(
                        dict(
                            set=compare_set,
                            metric=metric,
                            unit=unit,
                            first=fixed[rival.left[0, 0]],
                            second=fixed[rival.right[0, 0]],
                            right_weight=rival.weight[0, 0],
                            actual=values[0, focus],
                            bound=rival.value[0, 0],
                            **ci(result),
                        )
                    )
    return results, frontier


def run(tags):
    for group in ([s] for s in tags):
        process(group, "turn_" + group[0])
    if len(tags) > 1:
        process(tags, "turn_pool" + str(len(tags)))


def process(tags, prefix):
    a = pd.concat([audit(tag) for tag in tags], ignore_index=True)
    assert not a.duplicated(["item", "role", "level"]).any()
    plans = decisions(a)
    results, frontier = compare(plans)
    write(prefix + "_issued", a.to_dict("records"))
    write(prefix + "_methods", plans.to_dict("records"))
    write(prefix + "_shifts", shifts(a))
    write(prefix + "_diff", results)
    if frontier:
        write(prefix + "_frontier", frontier)
    summary = brief(plans)
    write(prefix, summary)
    print(
        prefix,
        pd.DataFrame(summary)
        .query("group=='all'")[
            ["method", "n", "f1", "em", "complete", "joint", "abstain", "prefill", "seconds"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+", choices=("pilot1", "test1", "test2", "test3"))
    x = p.parse_args()
    if ("pilot1" in x.tags and len(x.tags) > 1) or len(set(x.tags)) != len(x.tags):
        raise ValueError("Distinct test waves or pilot only")
    run(x.tags)
