"""Pin or fold a generated headline while retaining the exact intermediate evidence."""

import json
import sys
import time
from itertools import product

import numpy as np

from src.data import OUT
from src.headline import Evidence, clip, fold, forecast, learned

from .accounts_data import HOME, books, refs
from .accounts_metrics import normalize, rouge
from .common import write
from .draft_fit import drafts
from .phrase_policy import aims, estimates, settings

CHOICE = OUT / "headline.json"
SOURCES = ("direct", "graph")
GRID = list(product(SOURCES, (48, 72, 96, 120, 168), (-1.0, -0.5, 0.0, 0.5, 1.0)))


def panel(part):
    summaries = drafts(part, "tiny", additional=True)
    long = drafts(part, "short", additional=True)
    docs = books(part)
    truth = refs(part)
    terms = {k: estimates(part, k) for k in SOURCES}
    style = {k: aims(settings(k), "2")[1] for k in SOURCES}
    original = json.loads((HOME / f"scope-{part}.json").read_bytes())
    for i in sorted(long):
        assert i in summaries and truth[i][1]
        z = {k: style[k].scores(terms[k][i][:, 1]) for k in SOURCES}
        row = docs[i]
        t0 = time.perf_counter()
        h = Evidence.from_text(row.body, row.words, summaries[i]["text"])
        elapsed = time.perf_counter() - t0
        yield h, z, truth[i], clip(long[i]["text"], 144), original[i], elapsed


def compare(h, config, values):
    model, scale, condition = config
    u, g = values[model]
    a = h.pick(u, g, scale, condition)
    b = h.pick(u, g, scale, 0.0, False, a)
    c = h.pick(u, g, scale, 0.0, False)
    assert set(a) <= set(b)
    return a, b, c, h.describe(a, b, u, g)


def train():
    rows = list(panel("dev"))
    summary = []
    for config in GRID:
        scores = []
        model, scale, condition = config
        for h, z, ref, *_ in rows:
            a = h.pick(*z[model], scale, condition)
            scores.append(rouge(normalize(h.render(a, True)), normalize(ref[1])))
        summary.append(
            dict(
                model=model, scale=scale, condition=condition, n=len(scores), rougeL=np.mean(scores)
            )
        )
    write("headline_dev", summary)

    def best(policy):
        return GRID[max(policy, key=lambda i: summary[i]["rougeL"])]

    options = {
        "pinned": best(range(len(GRID))),
        "plain": best(i for i, opt in enumerate(GRID) if opt[2] == 0),
        "direct": best(i for i, opt in enumerate(GRID) if opt[0] == "direct"),
        "graph": best(i for i, opt in enumerate(GRID) if opt[0] == "graph"),
    }
    features = []
    changes = []
    for h, z, ref, *_ in rows:
        a, b, _, x = compare(h, options["pinned"], z)
        p = normalize(ref[1])
        features.append(x)
        changes.append(
            rouge(normalize(h.render(b, False)), p) - rouge(normalize(h.render(a, True)), p)
        )
    options["model"] = learned(features, changes)
    CHOICE.write_text(json.dumps(options, indent=2) + "\n")
    print({k: v for k, v in options.items() if k != "model"}, flush=True)


def outputs(part, opts):
    timings = []
    plans = []
    diagnostics = []
    xs = []
    costs = []
    refs_out = []
    for h, z, ref, bart, raw, seconds in panel(part):
        title = h.title
        start = time.perf_counter()
        a, b, c, x = compare(h, opts["pinned"], z)
        visible = h.render(a, True)
        folded = h.render(b, False)
        opened = h.render(c, False)
        elapsed = time.perf_counter() - start
        timings.append([seconds, elapsed])
        diagnostics.append(
            [
                len(title.split()),
                len(a),
                len(b),
                len(c),
                len(set(a) - set(b)),
                len(set(a) - set(c)),
                h.scope.omitted(a),
                h.scope.omitted(b),
                len(h.excerpts(a)),
                len(h.excerpts(b)),
            ]
        )
        xs.append(x)
        candidates = {}
        for tag in ("direct_same", "graph_strict", "graph_all2"):
            candidates[tag] = tuple(h.render(ids, False) for ids in raw[tag])
        candidates["released"] = (title, bart)
        candidates["trimmed"] = (title, clip(title + " " + bart, 144))
        candidates["pinned"] = (title, visible)
        candidates["history"] = (title, folded)
        candidates["fresh"] = (title, opened)
        for tag in ("direct", "graph", "plain"):
            p = opts[tag]
            idx = h.pick(*z[p[0]], p[1], p[2])
            candidates[tag] = (title, h.render(idx, True))
        candidates["free_direct"] = (title, candidates["direct_same"][1])
        candidates["free_graph"] = (title, candidates["graph_strict"][1])
        candidates["free_protected"] = (title, candidates["graph_all2"][1])
        assert all(
            len(v[0].split()) <= 48 and len(v[1].split()) <= 144 for v in candidates.values()
        )
        assert all(
            candidates[k][1].startswith(title) for k in ("pinned", "plain", "direct", "graph")
        )
        plans.append(candidates)
        costs.append(len(title.split()))
        refs_out.append(ref)
    z = forecast(xs, opts["model"])
    h = np.array(costs)
    for count in (25, 50, 75):
        n = len(h) * count // 100
        for name, value in (("conditional", z), ("length", h)):
            choose = fold(value, n)
            for i, plan in enumerate(plans):
                plan[f"{name}_{count}"] = plan["history"] if choose[i] else plan["pinned"]
    return plans, refs_out, z, h, diagnostics, timings


def summarize(text, refs_out, scores, words, name):
    names = list(text[0])
    n = len(text)
    size = 5000
    rng = np.random.default_rng(7851)
    draws = rng.multinomial(n, np.full(n, 1.0 / n), size=size).astype("d")
    valid = np.array([[bool(t) for t in pair] for pair in refs_out])
    raw = np.array(
        [
            [[rouge(normalize(row[k][j]), normalize(ref[j])) for j in (0, 1)] for k in names]
            for row, ref in zip(text, refs_out, strict=True)
        ]
    )
    lengths = np.array([[[len(row[k][j].split()) for j in (0, 1)] for k in names] for row in text])
    summary = []
    diff = []
    for label in ("tiny", "short", "all", "paired"):
        if label == "all":
            point = np.array([raw[valid[:, j], :, j].mean(0) for j in (0, 1)]).mean(0)
            total = (draws @ (raw * valid[:, None]).reshape(n, -1)).reshape(size, len(names), 2)
            dist = (total / (draws @ valid)[:, None]).mean(2)
            count = n
            average = np.array([lengths[valid[:, j], :, j].mean(0) for j in (0, 1)]).mean(0)
        else:
            if label == "paired":
                use = valid.all(1)
                val = raw[use].mean(2)
                average = lengths[use].mean((0, 2))
            else:
                j = int(label == "short")
                use = valid[:, j]
                val = raw[use, :, j]
                average = lengths[use, :, j].mean(0)
            count = use.sum()
            point = val.mean(0)
            dist = draws[:, use] @ val / draws[:, use].sum(1)[:, None]
        for j, k in enumerate(names):
            summary.append(dict(method=k, level=label, n=count, rougeL=point[j], words=average[j]))
            for ref in (
                "pinned",
                "history",
                "fresh",
                "conditional_50",
                "free_direct",
                "free_graph",
            ):
                if ref == k:
                    continue
                i = names.index(ref)
                lo, hi = np.quantile(dist[:, i] - dist[:, j], [0.025, 0.975])
                diff.append(
                    dict(
                        method=ref,
                        ref=k,
                        level=label,
                        n=count,
                        delta=point[i] - point[j],
                        lo=lo,
                        hi=hi,
                    )
                )
    write(name, summary)
    write(name + "_diff", diff)
    # Recompute the fixed quota on every resample for the allocation comparison.
    a = raw[:, names.index("pinned"), 1]
    b = raw[:, names.index("history"), 1]
    delta = b - a
    stats = []
    for fraction in (25, 50, 75):
        count = n * fraction // 100
        reference = a.mean() + count * delta.mean() / n
        for method, value in (("conditional", scores), ("length", words), ("oracle", delta)):
            keep = fold(value, count)
            order = np.argsort(-value, kind="stable")
            chosen = draws[:, order]
            remaining = count - chosen.cumsum(1) + chosen
            weights = np.minimum(chosen, np.maximum(0, remaining))
            assert (weights.sum(1) == count).all()
            change = weights @ delta[order] / n - count * (draws @ delta) / n**2
            q = a.mean() + delta[keep].sum() / n
            lo, hi = np.quantile(change, [0.025, 0.975])
            stats.append(
                dict(
                    method=method,
                    percent=fraction,
                    n=n,
                    folds=count,
                    rougeL=q,
                    uniform=reference,
                    gain=q - reference,
                    lo=lo,
                    hi=hi,
                    hidden_words=words[keep].sum() / n,
                    shown_title=words[~keep].sum() / n,
                )
            )
    write(name + "_quota", stats)
    # No expert text or generated prose is exported from the local scratch area.
    arms = names
    payload = dict(arms=arms, target=refs_out, output=[[r[k] for k in arms] for r in text])
    (HOME / (name + "_texts.json")).write_text(json.dumps(payload, ensure_ascii=False))


def test(part):
    opts = json.loads(CHOICE.read_text())
    text, yhat, z, h, d, t = outputs(part, opts)
    name = "headline_" + part
    summarize(text, yhat, z, h, name)
    v = np.asarray(d).mean(0)
    seconds = np.asarray(t).sum(0)
    keys = (
        "title",
        "pinned",
        "history",
        "fresh",
        "lost_history",
        "lost_fresh",
        "omitted_pinned",
        "omitted_history",
        "pinned_runs",
        "history_runs",
    )
    write(
        name + "_check",
        [dict(n=len(d), **dict(zip(keys, v, strict=True)), align=seconds[0], select=seconds[1])],
    )
    print(part, len(d), v, seconds, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            train()
        else:
            test(job)
