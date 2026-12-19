"""Select latent-path readers on validation volumes. Recompute reads on held-out volumes.

Only the measurement layer (audit) receives reference addresses. Crediting a reader
with 512 candidates means we must pay for the earlier full-volume mixed search.
"""

import json
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit

from src.data import OUT, RESULTS
from src.passage_paths import Paths, potentials, solve

from .common import bootstrap, write
from .facet_design import CACHE as FACETS
from .hop_data import titles
from .hop_eval import Evidence, records
from .path_design import STORE, read
from .path_fit import EPOCHS, HOPS, KINDS, SCALE, TREE, model, permutations, summary
from .volume_data import BASE
from .word_limits import full_labels

DECISION = OUT / "paths_choice.json"
STEPS = 24
TOLERANCE = 0.005
TIME = time.perf_counter
MEASURES = (
    "p1",
    "p3",
    "p5",
    "p8",
    "p16",
    "p32",
    "f8",
    "fraction",
    "any8",
    "words8",
    "w1024",
    "words",
)
VIEWS = (1, 3, 5, 8)


def gather(v, ids):
    return np.take_along_axis(v, ids, axis=1)


def competing(j):
    with np.load(BASE / f"connection-mixed-{j}.npz") as f:
        yield "topic", f["ids"], expit(f["topic"].astype("d"))
    with np.load(FACETS / f"panel-{j}.npz") as f:
        candidate = f["ids"]
    with np.load(FACETS / f"fit-{j}.npz") as f:
        for name in ("direct", "step", "coupled", "permuted", "leveled"):
            yield "previous_" + name, candidate, expit(f[name].astype("d"))


def audit(j):
    x, y = records(j, "volume")
    meta = Evidence(x, y)
    truth = full_labels(x, y)
    groups = meta.subsets("volume") if j != 37 else {}
    groups["corrected"] = meta.aligned
    groups["denominator"] = np.ones(meta.n, bool)
    groups = {k: m for k, m in groups.items() if m.any()}

    def evaluate(name, ids, score, priced=None):
        if (
            score.shape != ids.shape
            or not np.isfinite(score).all()
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
        ):
            raise ValueError(f"Bad ranks {name}")
        order = np.argsort(-score, axis=1, kind="stable")[:, :32]
        chosen = gather(ids, order)
        fraction = (
            np.bitwise_count(np.bitwise_or.accumulate(gather(truth["hits"], chosen), axis=1))
            / meta.needed[:, None]
        )
        # All policies may reorder their own best 32 by estimated benefit per word.
        length = meta.lengths[chosen]
        value = gather(score if priced is None else priced, order)
        paid_order = np.argsort(-value / length, axis=1, kind="stable")
        costs = np.cumsum(gather(length, paid_order), axis=1)
        under = costs <= 1024
        paid = gather(chosen, paid_order)
        actual = np.bitwise_count(np.bitwise_or.reduce(gather(truth["hits"], paid) * under, axis=1))
        correct = actual == meta.needed
        measures = {
            **{f"p{k}": fraction[:, k - 1] == 1 for k in (*VIEWS, 16, 32)},
            "f8": fraction[:, 7],
            "fraction": fraction[:, np.array(VIEWS) - 1].mean(axis=1),
            "any8": fraction[:, 7] > 0,
            "words8": length[:, :8].sum(axis=1),
            "w1024": correct,
            "words": (gather(length, paid_order) * under).sum(1),
        }
        out = []
        for subset, mask in groups.items():
            row = dict(book=j, subset=subset, method=name, n=int(mask.sum()))
            for k, v in measures.items():
                z = v[mask]
                if subset in ("denominator", "all") and not k.startswith("words"):
                    z = z * meta.aligned[mask] * (j != 37)
                row[k] = float(z.mean())
            out.append(row)
        return out

    return evaluate


class Reader:
    def __init__(self):
        self.counter = CatBoostClassifier().load_model(str(HOPS))
        self.tree = CatBoostClassifier().load_model(str(TREE))
        self.w = {}
        with np.load(SCALE) as f:
            self.center = f["mean"]
            self.sd = f["sd"]

    def weights(self, pair):
        if pair not in self.w:
            with np.load(model(*pair)) as f:
                self.w[pair] = dict(f)
        return self.w[pair]

    def forecast(self, local):
        x = local.astype("f")
        q = self.counter.predict_proba(summary(x), thread_count=1)
        t = self.tree.predict(
            x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=1
        )
        return q, expit(t.reshape(x.shape[:2]))

    def potentials(self, key, x, v, perm, action=None):
        return potentials(self.weights(key), x, v, self.center, self.sd, action or key[0], perm)


def scores(p, v, q, include=False):
    a = np.empty_like(p)
    any_use = np.empty_like(p)
    for i in range(len(p)):
        family = Paths(p[i], v[i], q[i])
        a[i] = family.share
        if include:
            any_use[i] = family.inclusion()
    return a, any_use


def timestamps(j, method, n, t, stage="network"):
    return dict(book=j, n=n, method=method, stage=stage, seconds=TIME() - t)


def initial(part, r, choice):
    all_rows = []
    times = []
    for j in titles(part):
        test = audit(j)
        t = TIME()
        ids, x, u = read(j)
        n = len(ids)
        perm = permutations(j, n, u.shape[2])
        times.append(timestamps(j, "shared", n, t, "open"))
        t = TIME()
        counts, tree = r.forecast(x)
        times.append(timestamps(j, "tree_and_count", n, t))
        all_rows.extend(test("tree", ids, tree))
        raw = np.broadcast_to(np.arange(ids.shape[1], 0, -1), ids.shape)
        all_rows.extend(test("mixed", ids, raw))
        for name, other, score in competing(j):
            all_rows.extend(test(name, other, score))
        for kind in KINDS:
            for epoch in EPOCHS if not choice else [choice["epochs"][kind]]:
                name = f"{kind}_{epoch}"
                t = TIME()
                p, v = r.potentials((kind, epoch), x, u, perm)
                times.append(timestamps(j, name, n, t))
                if kind == "direct":
                    primary = p
                else:
                    t = TIME()
                    primary, _ = scores(p, v, counts)
                    times.append(timestamps(j, name, n, t, "share"))
                all_rows.extend(test(name, ids, primary))
        print(
            "first",
            part,
            j,
            round(sum(a["seconds"] for a in times if a["book"] == j), 2),
            flush=True,
        )
    return pd.DataFrame(all_rows), times


def detailed(part, r, epochs):
    rows = []
    history = []
    times = []
    for j in titles(part):
        test = audit(j)
        ids, x, u = read(j)
        n = len(ids)
        perm = permutations(j, n, u.shape[2])
        counts, tree = r.forecast(x)
        key = ("path", epochs["path"])
        p, v = r.potentials(key, x, u, perm)
        t = TIME()
        uses, inclusion = scores(p, v, counts, True)
        times.append(timestamps(j, "ordered", n, t, "share_and_inclusion"))
        candidates = {"presence": inclusion, "starts": p}
        for action in ("disorder", "direct", "pool"):
            b, e = r.potentials(key, x, u, perm, action)
            candidates["ablate_" + action] = b if action == "direct" else scores(b, e, counts)[0]
        candidates["uniform_count"] = scores(p, v, np.full_like(counts, 0.25))[0]
        candidates["single_count"] = scores(
            p, v, np.broadcast_to([1.0, 0.0, 0.0, 0.0], counts.shape)
        )[0]
        for kind in KINDS:
            b, e = r.potentials((kind, epochs[kind]), x, u, perm)
            raw = b if kind == "direct" else scores(b, e, counts)[0]
            for w in (0.25, 0.5, 0.75):
                candidates[f"tree_{kind}_{int(w * 100)}"] = (
                    np.maximum(tree, 1e-50) ** (1 - w) * raw**w
                )
        for alpha in (1.0, 0.5):
            code = int(100 * alpha)
            one = np.empty_like(p)
            active = np.empty_like(p)
            tight = np.empty_like(p)
            begin = TIME()
            for i in range(n):
                t = TIME()
                laws = Paths(p[i], v[i], counts[i])
                ready = TIME()
                trail = []
                picked = None
                t_early = t1 = None
                for state in solve(laws, weight=alpha, steps=STEPS):
                    trail.append(state)
                    if state.round <= 1:
                        one[i] = state.credit
                        t1 = TIME()
                    if picked is None and state.worst <= TOLERANCE:
                        picked = state
                        t_early = TIME()
                final = trail[-1]
                end = TIME()
                if picked is None:
                    picked = final
                    t_early = end
                active[i] = picked.credit
                tight[i] = final.credit
                if not np.allclose(trail[0].credit, uses[i], atol=2e-10):
                    raise AssertionError("Credit drift")
                history.append(
                    dict(
                        book=j,
                        item=i,
                        weight=alpha,
                        open=ready - t,
                        one=t1 - t,
                        adaptive=t_early - t,
                        full=end - t,
                        initial=trail[0].worst,
                        first=trail[min(1, len(trail) - 1)].worst,
                        steps=picked.round,
                        worst=picked.worst,
                        miss=int(picked.worst > TOLERANCE),
                        last=final.worst,
                        gap=final.gap,
                        changed=int(set(trail[0].order[:32]) != set(final.order[:32])),
                        initial8=trail[0].values[8],
                        last8=final.values[8],
                        initial32=trail[0].values[32],
                        last32=final.values[32],
                    )
                )
            times.append(timestamps(j, f"weight_{code}", n, begin, "all_steps"))
            candidates[f"one_{code}"] = one
            candidates[f"adaptive_{code}"] = active
            candidates[f"solved_{code}"] = tight
        for method, s in candidates.items():
            rows.extend(test(method, ids, s))
        # Save scores for an internal, independent timing pass. The table contains
        # only predictions and no references. It stays in the rebuildable cache.
        np.savez(STORE / f"signals-{j}.npz", p=p, v=v, q=counts, ids=ids, uses=uses, tree=tree)
        print(
            "detail",
            part,
            j,
            round(sum(a["seconds"] for a in times if a["book"] == j), 2),
            flush=True,
        )
    return pd.DataFrame(rows), history, times


def aggregate(frame):
    assert not frame.duplicated(["book", "subset", "method"]).any()
    return (
        frame.groupby(["method", "subset"], as_index=False)
        .agg({**{k: "mean" for k in MEASURES}, "book": "size", "n": "sum"})
        .rename(columns={"book": "books"})
    )


def winner(leader, names):
    options = leader[leader.method.isin(names)]
    return (
        options.sort_values(
            ["p32", "p8", "fraction", "method"], ascending=[False, False, False, True]
        )
        .iloc[0]
        .method
    )


def select(leader, epochs):
    entry = [f"{k}_{ep}" for k, ep in epochs.items()]
    filters = [
        "presence",
        "uniform_count",
        "single_count",
        "ablate_disorder",
        "ablate_pool",
        "ablate_direct",
        "starts",
    ]
    flow = [f"{key}_{num}" for key in ("one", "adaptive", "solved") for num in (50, 100)]
    mixed = [s for s in leader.method if s.startswith("tree_")]
    controlled = ["tree", *entry, *filters]
    direct = [*controlled, *mixed]
    return dict(
        epochs=epochs,
        start=f"path_{epochs['path']}",
        unmixed=winner(leader, controlled),
        no_solve=winner(leader, direct),
        best_flow=winner(leader, flow),
        selected=winner(leader, direct + flow),
    )


def differences(frame, choice):
    views = ["primary", "hop4", "distant"]
    out = []
    for label in views:
        a = frame[frame.subset == label]
        lookup = {k: b.sort_values("book") for k, b in a.groupby("method")}
        refs = [
            "mixed",
            "topic",
            "previous_permuted",
            "previous_leveled",
            "previous_coupled",
            "tree",
            *[f"{k}_{e}" for k, e in choice["epochs"].items()],
            "presence",
            "ablate_disorder",
            "ablate_pool",
            "one_100",
            "solved_100",
            "one_50",
            "solved_50",
            choice["no_solve"],
            choice["best_flow"],
        ]
        for method in dict.fromkeys([choice["selected"], choice["best_flow"], choice["start"]]):
            baseline = lookup[method]
            for other in dict.fromkeys(refs):
                if method == other:
                    continue
                alt = lookup[other]
                books = baseline.book.to_numpy()
                assert np.array_equal(books, alt.book.to_numpy())
                for key in (
                    ("p32", "p8", "fraction", "w1024", "words8")
                    if label == "primary"
                    else ("p32", "p8")
                ):
                    diff = baseline[key].to_numpy() - alt[key].to_numpy()
                    delta, lo, hi = bootstrap(diff, books, n=5000)
                    out.append(
                        dict(
                            subset=label,
                            measure=key,
                            method=method,
                            control=other,
                            books=len(books),
                            mean=baseline[key].mean(),
                            other=alt[key].mean(),
                            delta=delta,
                            lo=lo,
                            hi=hi,
                        )
                    )
    return out


def evaluate(part):
    if part not in ("val", "test"):
        raise ValueError("Check phase")
    reader = Reader()
    choice = json.loads(DECISION.read_text()) if part == "test" else None
    base, times = initial(part, reader, choice)
    if choice is None:
        leader = aggregate(base)
        leader = leader[leader.subset == "primary"]
        epochs = {
            k: int(winner(leader, [f"{k}_{e}" for e in EPOCHS]).split("_")[-1]) for k in KINDS
        }
    else:
        epochs = choice["epochs"]
    follow, history, detail = detailed(part, reader, epochs)
    tag = f"path_{part}"
    all_rows = pd.concat([base, follow], ignore_index=True)
    mean = aggregate(all_rows)
    main = mean[mean.subset == "primary"]
    if choice is None:
        choice = select(main, epochs)
        DECISION.write_text(json.dumps(choice, indent=2) + "\n")
    print(choice, flush=True)
    print(main.sort_values("p32", ascending=False).head(6).to_string(index=False), flush=True)
    all_rows.to_csv(RESULTS / (tag + "_books.csv"), index=False)
    mean.to_csv(RESULTS / (tag + ".csv"), index=False)
    write(tag + "_steps", history)
    write(tag + "_time", times + detail)
    write(tag + "_diff", differences(all_rows, choice))


if __name__ == "__main__":
    evaluate(sys.argv[1])
