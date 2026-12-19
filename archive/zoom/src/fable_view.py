"""Choose visible sections without consulting an evidence or answer record."""

from time import perf_counter as clock

import numpy as np
from scipy.special import expit, softmax

from .fable import LIMITS, WIDTH, check, solve
from .fable_model import BUDGETS, RULES, additive, independent, laws
from .native import extension

MODES = {"capped": LIMITS, "slots": (10000000,) * 3}
RANKINGS = ("first", "sample", "member")
CONTROLS = ("path_greedy", "path_sum", "path_only", "path_fresh")


def direct_names(budget):
    check(budget in BUDGETS)
    methods = ["bm25"]
    if budget != "word":
        methods.extend(["bge", "late"])
    if budget == "joint":
        methods.append("joint")
    if len(methods) > 1:
        methods.append("rrf")
    methods.extend(RANKINGS)
    methods.extend("sum_" + k for k in RANKINGS)
    methods.append("independent")
    return tuple(methods)


def choose(scores, budget):
    def winner(group):
        return max(
            group, key=lambda k: (scores[k]["complete"], scores[k]["fraction"], -scores[k]["words"])
        )

    return dict(path=winner(RULES), direct=winner(direct_names(budget)))


def methods(budget, choice=None):
    if choice is None:
        return (*direct_names(budget), "shortest", *RULES)
    check(choice["path"] in RULES and choice["direct"] in direct_names(budget))
    return (*direct_names(budget), "shortest", choice["path"], *CONTROLS)


def greedy(raw, words, cap):
    q, n = raw.shape
    check(n == len(words) and n <= 63 and np.isfinite(raw).all())
    order = np.argsort(-raw, axis=1, kind="stable")
    rows = np.zeros((q, 3), dtype="u8")
    for j, candidates in enumerate(order):
        used = visible = count = 0
        for slot, (k, w) in enumerate(zip(WIDTH, cap, strict=True)):
            for p in candidates:
                if count == k:
                    break
                key = 1 << int(p)
                if visible & key or used + int(words[p]) > w:
                    continue
                count += 1
                used += int(words[p])
                visible |= key
            rows[j, slot] = visible
    return rows


def charges(masks, words, cap, nested=True):
    n = len(words)
    check(0 < n <= 63 and masks.dtype.kind in "ui" and masks.ndim == 2 and masks.shape[1] == 3)
    check(all(0 <= int(x) < (1 << n) for x in masks.ravel()) and len(masks) > 0)
    flags = (masks.astype("u8")[:, :, None] >> np.arange(n, dtype="u8")) & np.uint64(1)
    wordcount = flags.astype("i8") @ np.array(words, "i8")
    old = np.zeros_like(flags)
    old[:, 1:] = flags[:, :-1]
    lost = (old * (1 - flags)).astype("i8") @ np.array(words, "i8")
    check(
        np.all(np.asarray(words) > 0) and np.all(wordcount <= cap) and np.all(flags.sum(2) <= WIDTH)
    )
    check(not nested or np.all(lost == 0))
    return wordcount, lost


def compare(a, b):
    check(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
    check(np.all(a[2][:, 0] <= b[2][:, 0]) and np.array_equal(a[2][:, 1], b[2][:, 1]))
    check(np.all(b[2][:, 0] >= b[2][:, 1]) and np.all(a[2][:, 0] >= a[2][:, 1]))


def book(budget, mode, words, raw, pred, choice=None):
    q, n = pred["first"].shape
    cap = MODES[mode]
    check(n == len(words))
    values = {k: softmax(pred[k], axis=1) for k in RANKINGS[:2]}
    values["member"] = np.clip(expit(pred["member"]), 1.0e-12, 1 - 1.0e-12)
    out = {name: greedy(y, words, cap) for name, y in {**raw, **values}.items()}
    for name in RANKINGS:
        out["sum_" + name] = solve([additive(w) for w in values[name]], words, cap)[0]
    out["independent"] = solve([independent(v) for v in values["member"]], words, cap)[0]
    out["shortest"] = greedy(-np.broadcast_to(words, (q, n)), words, cap)
    # Check every configuration of the proposed law against unrestricted search.
    stats = []
    for name in RULES if choice is None else (choice["path"],):
        paths = laws(pred, name)
        fast = solve(paths, words, cap)
        allsets = solve(paths, words, cap, False)
        compare(fast, allsets)
        out[name] = fast[0]
        used = fast[2]
        stats.append(
            dict(
                method=name,
                queries=q,
                sections=n,
                examined=int(used[:, 0].sum()),
                full=int(allsets[2][:, 0].sum()),
                common=int(used[:, 1].sum()),
                bounds=int(used[:, 2].sum()),
                cuts=int(used[:, 3].sum()),
                unchanged=int(np.sum(used[:, 0] == allsets[2][:, 0])),
                predicted=fast[1].mean(),
                predicted_first=fast[1][:, 0].mean(),
                predicted_middle=fast[1][:, 1].mean(),
                predicted_last=fast[1][:, 2].mean(),
            )
        )
        if choice is not None:
            prob = np.stack([m.solve(np.ones(n))[1] for m in paths])
            out["path_greedy"] = greedy(prob, words, cap)
            out["path_sum"] = solve([additive(v) for v in prob], words, cap)[0]
            out["path_only"] = solve([additive(m.start * m.stop) for m in paths], words, cap)[0]
            out["path_fresh"] = allsets[3]
    names = methods(budget, choice)
    check(tuple(out) == names)
    position = np.stack(list(out.values()))
    check(position.shape == (len(out), q, 3))
    for k, row in out.items():
        charges(row, words, cap, k != "path_fresh")
    return position, stats


def measure(pred, name, words, mode, expected, seed, repeats=7):
    law = laws(pred, name)
    x = np.stack([v.matrix() for v in law])
    w = np.ascontiguousarray(words, "i")
    cap = np.array(MODES[mode], "i")
    native = extension("fable")
    a, b = [native.solve(x, w, cap, tag) for tag in (True, False)]
    compare(a, b)
    check(np.array_equal(a[0], expected))
    out = []
    g = np.random.default_rng(seed)
    swap = g.permutation(np.arange(repeats) % 2)
    for i, reverse in enumerate(swap):
        for slot, flag in enumerate((bool(reverse), not bool(reverse))):
            start = clock()
            run = native.solve(x, w, cap, flag)
            dt = clock() - start
            reference = a if flag else b
            check(all(np.array_equal(r, t) for r, t in zip(reference, run, strict=True)))
            out.append(
                dict(
                    round=i,
                    slot=slot,
                    screen=int(flag),
                    method=name,
                    queries=len(x),
                    sections=len(w),
                    examined=int(run[2][:, 0].sum()),
                    seconds=dt,
                )
            )
            del run
    return out
