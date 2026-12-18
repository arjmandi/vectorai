"""Post-hoc diagnostics. Check the two changed tokens and trace the original ranking law."""

import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from src.field import RHO, WEIGHTS, analytic, solve_grid
from src.memory import get_level
from src.reader import latent_at, predict
from src.tokenflow import cases, index, unpack
from src.values import load_values

from .attribution import check, decisions, get, ranks, report, verify_plan
from .attribution_grade import pairtable, vector
from .common import BOOKS, OUT, read, supports


def solve64(params):
    w = WEIGHTS.astype("d")
    value = np.zeros(params.shape[:-1], "d")
    for _ in range(72):
        value = np.tanh(params + RHO * value[..., None]) @ w
    residual = np.tanh(params + RHO * value[..., None]) @ w - value
    check(abs(residual).max() < 2e-15)
    return value


def law(b):
    ref = get("context_" + b)
    q = np.load(OUT / f"{b}-queries.npy")
    x = get_level(b)
    _, p = x.params(q)
    p = p.astype("d")
    w = WEIGHTS.astype("d")
    use = p @ w
    scores = {
        "weighted": use,
        "linear": use / (1 - RHO * w.sum()),
        "first": np.tanh(p) @ w,
        "nonlinear": solve64(p),
        "generated": ref["draw33"],
    }
    check(np.array_equal(ranks(scores["weighted"]), ranks(scores["linear"])))
    gold = supports(b)
    summary, trace = [], []
    grades = {}
    for name, val in scores.items():
        g = decisions(val, use, gold)
        grades[name] = g
        if name in ("weighted", "nonlinear"):
            key = "weighted" if name == "weighted" else "equilibrium"
            order = ranks(val)
            prior = ranks(ref[key])
            check(np.array_equal(np.sort(order[:, :3]), np.sort(prior[:, :3])), key)
        summary.append(
            dict(
                book=b,
                method=name,
                n=len(g),
                **{k: int(vector(g, k).sum()) for k in ("any1", "any3", "all3", "same3")},
            )
        )
    for i, targets in enumerate(gold):
        for name, val in scores.items():
            row = grades[name][i]
            trace.append(
                dict(
                    book=b,
                    question=i + 1,
                    method=name,
                    rank=row["rank"],
                    ids=row["ids"],
                    evidence=" ".join(map(str, sorted(targets))),
                    best_score=f"{max(val[i, j] for j in targets):.9f}",
                    threshold=f"{np.sort(val[i])[-3]:.9f}",
                )
            )
    return grades, summary, trace, p, scores


def croquet(p, scores):
    q = 23
    wanted = 298
    check(supports("alice")[q] == {wanted})
    rows = []
    for j in sorted({wanted} | {int(i) for v in scores.values() for i in ranks(v)[q, :3]}):
        rows.append(
            dict(
                passage=j,
                annotated=int(j == wanted),
                **{k: f"{p[q, j, i]:.8f}" for i, k in enumerate(("own", "prev", "next", "linked"))},
                **{k: f"{v[q, j]:.9f}" for k, v in scores.items()},
            )
        )
    return rows


def exact_on_grid(p, n, block=24):
    grid = np.linspace(-1.0, 1.0, n, dtype="f")
    parts = []
    for chunk in range(0, len(p), block):
        parts.append(solve_grid(analytic(p[chunk : chunk + block, None, :], grid)))
    return np.concatenate(parts)


def boundary(b):
    v = get("words_" + b)
    truth, offsets = load_values(b)
    idx = np.flatnonzero(v["learned33"] != v["learned65537"])
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    w = np.load(OUT / "probe.npy")
    dict32 = np.load(OUT / "dictionary.npy")
    previous = next(row for row in read("word_grids") if row["book"] == b and row["nodes"] == "257")
    old = np.sort(np.random.default_rng(433).choice(len(truth), 2048, replace=False))
    sample = predict(latent_at(b, old, 257) @ w[:-1] + w[-1], dict32)
    check(int((sample == truth[old]).sum()) == int(previous["matches"]))
    check(int((sample == v["learned33"][old]).sum()) == int(previous["same33"]))
    if not len(idx):
        return []
    with np.load(OUT / f"{b}-latent.npz") as f:
        addr = index(unpack(f["packed"], 3, 384), 3)[idx]
    p = cases(3)[addr]
    w = w.astype("d")
    dictionary = dict32.astype("d")
    out = []

    def add(source, n, z, expected=None):
        for i, j in enumerate(idx):
            y = (z[i].astype("d") @ w[:-1] + w[-1]) @ dictionary.T
            a, c = np.argsort(-y, kind="stable")[:2]
            if expected is not None:
                check(a == expected[j], b, j, source, n)
            out.append(
                dict(
                    book=b,
                    position=j,
                    passage=offsets.searchsorted(j, side="right") - 1,
                    source=source,
                    nodes=n,
                    truth=tok.id_to_token(int(truth[j])),
                    winner=tok.id_to_token(int(a)),
                    next=tok.id_to_token(int(c)),
                    margin=f"{y[a] - y[c]:.12f}",
                )
            )

    for n in (17, 33, 65, 129, 65537):
        add("generated", n, latent_at(b, idx, n), v[f"learned{n}"])
        add("analytic", n, exact_on_grid(p.reshape(-1, 4), n).reshape(-1, 384))
    add("equilibrium", 0, solve64(p.astype("d")))
    return out


def run(mode):
    verify_plan()
    torch.set_num_threads(1)
    summary, examples, borders, comparisons = [], [], [], []
    grades = {}
    for b in BOOKS:
        grades[b], s, t, p, values = law(b)
        if b == "alice":
            report("croquet", croquet(p, values), mode)
        summary += s
        examples += t
        borders += boundary(b)
        print(b, len(borders), flush=True)
    for metric in ("any1", "any3", "all3"):
        data = {b: {k: vector(g, metric) for k, g in grades[b].items()} for b in BOOKS}
        pairtable(
            comparisons,
            "law",
            metric,
            [
                ("linear", "weighted"),
                ("first", "weighted"),
                ("nonlinear", "first"),
                ("generated", "nonlinear"),
            ],
            data,
        )
    report("law", summary, mode)
    report("law_pairs", comparisons, mode)
    report("trace", examples, mode)
    report("boundary", borders, mode)


if __name__ == "__main__":
    run(sys.argv[1])
