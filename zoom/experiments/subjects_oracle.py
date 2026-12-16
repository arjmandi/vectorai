"""Diagnostic only. Requires previously sealed before-label forecasts and grades."""

import numpy as np

from src.edge_data import digest
from src.influence_grade import grade
from src.reading_budget import log_wait
from src.role_eval import ceiling, measures
from src.subjects import matches
from src.subjects_oracle import best, requirement
from src.subjects_policy import fast
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .hop_data import FILES, HOME
from .role_panel import labels
from .subjects_fit import parse
from .subjects_read import plans, source
from .volume_data import full


def membership(data):
    import pyarrow.parquet as pq

    verify("SUBJECTS-RESULTS.sha256")
    questions = {q for b in titles("test") for q in full(b)["questions"]}
    keys = {}
    for k in sorted(FILES):
        if not k.endswith(".parquet"):
            continue
        p = HOME / k
        if digest(p) != FILES[k]["sha256"]:
            raise ValueError("Different source")
        for r in pq.read_table(p, columns=["question", "keywords"]).to_pylist():
            q = r["question"]
            if q in questions:
                if q in keys:
                    raise ValueError("Duplicated request")
                keys[q] = parse(r["keywords"])
    out = []
    for b in titles("test"):
        x = full(b)
        sel = data["title"] == b
        terms = [keys[q] for q in x["questions"]]
        vocab = sorted(set(terms))
        if not all(vocab):
            raise ValueError("Missing keyword")
        _, m = matches(x["docs"], vocab)
        index = np.array([vocab.index(t) for t in terms])
        out.append(m[index[:, None], data["ids"][sel]])
    return np.vstack(out)


def diagnostic(priority, w, meta, matched):
    ix = np.argsort(-priority, axis=1, kind="stable")
    cost, bits, flag = (np.take_along_axis(t, ix, axis=1) for t in (w, meta.hits, matched))
    all_terms = np.ones_like(flag)
    joint = requirement(cost, bits, all_terms)
    group = requirement(cost, bits, flag)
    rest = requirement(cost, bits, ~flag)
    bound = dict(
        one_list=best(joint),
        two_lists=best(group, rest),
        matches_only=best(group),
        unconstrained=ceiling(bits, cost, meta.count, (1024,))[:, 0],
        all_shortlist=np.bitwise_count(np.bitwise_or.reduce(bits, axis=1)),
        all_matching=np.bitwise_count(np.bitwise_or.reduce(bits * flag, axis=1)),
    )
    show = fast(priority, w)[:, 0]
    change = priority + matched * (1.0 + np.ptp(priority, axis=1, keepdims=True))
    # Resolve exact ties by the original address. Check the boosted comparison
    # by composing the two stable orders directly, with no floating offset.
    split = np.argsort(~flag, axis=1, kind="stable")
    chosen = np.take_along_axis(ix, split, axis=1)
    rank = -np.argsort(chosen, axis=1)
    boosted = fast(rank, w)[:, 0]
    np.testing.assert_array_equal(boosted, fast(change, w)[:, 0])
    strict = boosted & matched
    actions = dict(original=show, matches_first=boosted, omit_rest=strict)
    answer = {}
    for name, q in actions.items():
        score = grade(q[:, None, :], w, meta.hits, meta.count, "single")
        answer[name] = {k: v[:, 0] for k, v in score.items()}
        cover = np.bitwise_count(np.bitwise_or.reduce(meta.hits * q, axis=1))
        cap = {"original": "one_list", "matches_first": "two_lists", "omit_rest": "matches_only"}[
            name
        ]
        if (cover > bound[cap]).any():
            raise ArithmeticError("Violated reverse bound")
    if (
        np.any(bound["two_lists"] < bound["one_list"])
        or np.any(bound["two_lists"] > bound["unconstrained"])
        or np.any(bound["unconstrained"] > bound["all_shortlist"])
    ):
        raise ArithmeticError("Incorrect feasible region")
    for name, v in bound.items():
        answer[name] = dict(
            complete=v == meta.count,
            fraction=v / meta.count,
            any=v > 0,
            items=np.full(len(v), -1.0),
            words=np.full(len(v), -1.0),
        )
    out = []
    base = answer["original"]["complete"]
    for k, m in answer.items():
        for pop in ("primary", "one", "four", "all", "corrected"):
            use = meta.populations()[pop]
            summary, _ = measures(meta.title, use, m)
            x = m["complete"]
            out.append(
                dict(
                    method=k,
                    subset=pop,
                    hits=int((x & use).sum()),
                    gained=int((x & ~base & use).sum()),
                    lost=int((~x & base & use).sum()),
                    **summary,
                )
            )
    return out


def main():
    for k in ("SUBJECTS-ORACLE", "SUBJECTS-ORDERS", "SUBJECTS-RESULTS", "SUBJECTS-BOUND"):
        verify(k + ".sha256")
    data, panel = source("test")
    meta = labels(data, "test")
    x = membership(data)
    local = np.vstack([p["base64"] for p in panel.values()])
    price = plans()[64].price
    out = diagnostic(local - price * log_wait(data["words"], 1024), data["words"], meta, x)
    if out[0]["hits"] != 751:
        raise ArithmeticError("Changed original")
    write("subjects_oracle", out)
    for r in out:
        if r["subset"] in ("primary", "four"):
            print(
                r["method"],
                r["subset"],
                r["hits"],
                round(r["complete"], 4),
                round(r["fraction"], 4),
            )


if __name__ == "__main__":
    main()
