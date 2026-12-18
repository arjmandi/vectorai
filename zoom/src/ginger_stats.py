"""Grouped, paired English transfer contrasts. Do not select or refit from this panel."""

import numpy as np

from .caraway_stats import DRAWS, SEED, ci, cluster_boot, group_ids, ordered
from .chervil_field import METHODS
from .ginger_choose import ANSWER, CUE, DIRECT, INDEX, LABELS, NESTED, TARGET, THREE
from .ginger_labels import COUNTS, TASKS
from .ginger_read import MODES
from .guten import WIDTHS, check

PARTS = {"all": (1031, 929), "clear": (711, 668), "other": (320, 261)}
SCREENS = tuple(f"{m}_{k}" for m in MODES for k in LABELS)
ACTIONS = tuple(f"{m}_{k}" for m in MODES for k in METHODS)
H = len(LABELS) + TARGET
A = len(METHODS) + ANSWER
FEATURES = (1, 2, 3, 5)


def pack(stream):
    group = {k: [] for k in PARTS}
    names = (SCREENS, ACTIONS, TASKS, COUNTS)
    out = {
        k: np.asarray(v)
        for k, v in zip(("screens", "actions", "tasks", "counts"), names, strict=True)
    }
    records = {k: [] for k in PARTS}
    for j, (title, clear, results) in enumerate(stream):
        if j == 0:
            out["keys"] = np.asarray(list(results[0][1]))
            out["supply"] = np.asarray(list(results[0][2]))
        qa = np.concatenate([r[0] for r in results])
        screen = np.stack([np.concatenate([r[1][k] for r in results]) for k in out["keys"]])
        support = np.array([[r[2][k] for k in out["supply"]] for r in results], "i")
        check(qa.shape == (len(ACTIONS), len(TASKS), len(COUNTS)))
        check(screen.shape == (len(out["keys"]), len(SCREENS), 3))
        v = screen[out["keys"].tolist().index("text")]
        check(((v == 0) | (v == 1)).all())
        all_values = np.r_[1, v.ravel(), qa[:, :, FEATURES].ravel()]
        for part in ("all", "clear" if clear else "other"):
            group[part].append(title)
            records[part].append(all_values)
            for name, value in (("display", screen), ("qa", qa), ("opportunities", support)):
                k = part + "_" + name
                if k not in out:
                    out[k] = np.zeros_like(value, "d")
                out[k] += value
        if (j + 1) % 200 == 0:
            print("English", j + 1, flush=True)
    for part in PARTS:
        idx = group_ids(group[part])
        check((len(idx), len(set(idx))) == PARTS[part])
        mat = np.zeros((max(idx) + 1, len(records[part][0])), "d")
        np.add.at(mat, idx, np.stack(records[part]))
        by = ordered(mat)
        end = 1 + len(SCREENS) * 3
        check(by[:, :end].max() < 32768 and np.equal(by[:, :end], by[:, :end].astype("i2")).all())
        out[part + "_titles"] = by[:, :end].astype("i2")
        out[part + "_answers"] = by[:, end:].reshape(
            len(by), len(ACTIONS), len(TASKS), len(FEATURES)
        )
    for k in ("display", "qa", "opportunities"):
        check(
            np.allclose(out["all_" + k], out["clear_" + k] + out["other_" + k], rtol=0, atol=1.0e-9)
        )
    return out


def restore(d, part):
    check(tuple(d["screens"]) == SCREENS and tuple(d["actions"]) == ACTIONS)
    check(tuple(d["tasks"]) == TASKS and tuple(d["counts"]) == COUNTS)
    titles = d[part + "_titles"]
    sizes = titles[:, 0]
    check((sizes.sum(), len(sizes)) == PARTS[part] and (sizes > 0).all())
    hits = titles[:, 1:].reshape(len(sizes), len(SCREENS), 3)
    display = dict(zip(d["keys"].tolist(), d[part + "_display"], strict=True))
    check(
        (hits >= 0).all()
        and (hits <= sizes[:, None, None]).all()
        and np.array_equal(hits.sum(0), display["text"])
    )
    qa = d[part + "_qa"]
    raw = d[part + "_answers"]
    check(np.allclose(raw.sum(0), qa[:, :, FEATURES], rtol=0, atol=1.0e-9))
    for k in ("eligible", "issued", "false"):
        check(np.equal(qa[:, 1, COUNTS.index(k)], qa[:, 2, COUNTS.index(k)]).all())
    opportunity = [
        dict(zip(d["supply"].tolist(), v.astype("i"), strict=True))
        for v in d[part + "_opportunities"]
    ]
    return sizes, hits, display, qa, raw, opportunity


def controls():
    small, same, plain = (np.tile(a, 2) for a in (THREE, ~CUE & NESTED, DIRECT))
    old = np.arange(len(SCREENS)) < len(LABELS)
    another = np.arange(len(SCREENS)) != H
    return {
        "direct": np.flatnonzero(small & plain),
        "matched": np.flatnonzero(small & plain & same),
        "all": np.flatnonzero(small & another),
        "all_matched": np.flatnonzero(small & another & same),
        "trained_direct": np.flatnonzero(small & plain & ~old),
        "original_direct": np.flatnonzero(small & plain & old),
        "six_direct": np.flatnonzero(plain),
        "six_all": np.flatnonzero(another),
        "original": [TARGET],
        "forward": [H - 3],
        "independent": [H - 2],
        "backward": [H - 1],
    }


def compare(part, sizes, hits, draws=DRAWS):
    point = 100 * hits.sum(0) / sizes.sum()
    trials = cluster_boot(hits, sizes, draws=draws)
    trials *= 100
    output = []
    for group, options in controls().items():
        # Block the maximization to avoid a second large bootstrap tensor.
        frontier = np.zeros_like(trials[:, 0])
        constant = np.zeros(len(trials))
        for start in range(0, len(options), 24):
            y = trials[:, options[start : start + 24], :]
            frontier = np.maximum(frontier, y.max(1))
            constant = np.maximum(constant, y.mean(2).max(1))
        leader = point[options].argmax(0)
        single = int(point[options].mean(1).argmax())
        for j, label in enumerate((*map(str, WIDTHS), "mean", "fixed")):
            if j < 3:
                ref = options[leader[j]]
                mine, other, who = point[H, j], point[ref, j], SCREENS[ref]
                diff = trials[:, H, j] - frontier[:, j]
            elif j == 3:
                mine, other, who = point[H].mean(), point[options].max(0).mean(), "per_width"
                diff = (trials[:, H] - frontier).mean(1)
            else:
                ref = options[single]
                mine, other, who = point[H].mean(), point[ref].mean(), SCREENS[ref]
                diff = trials[:, H].mean(1) - constant
            output.append(
                dict(
                    part=part,
                    width=label,
                    against=group,
                    leader=who,
                    controls=len(options),
                    n=int(sizes.sum()),
                    titles=len(sizes),
                    mine=mine,
                    rival=other,
                    delta=mine - other,
                    **ci(diff, 3),
                    seed=SEED,
                    draws=draws,
                )
            )
    return output


def summary(part, n, m, opportunity):
    report = []
    for i in range(len(SCREENS)):
        a, b = divmod(i, len(LABELS))
        totals = opportunity[a]
        for j, width in enumerate(WIDTHS):
            v = {k: float(row[i, j]) for k, row in m.items()}
            row = dict(
                part=part,
                mode=MODES[a],
                view=LABELS[b],
                pointer=METHODS[INDEX[b]],
                width=width,
                n=n,
                direct=int(DIRECT[b]),
                three=int(THREE[b]),
                nested=int(NESTED[b]),
                wide=int(not CUE[b]),
                primary=int(i == H),
                visible=100 * v["text"] / n,
                average=v["words"] / n,
                excerpts=v["runs"] / n,
                **v,
            )
            for prefix in ("", "field_"):
                for trim in ("", "trim_"):
                    den = max(v[prefix + "given"] + totals["short_gold"], 1)
                    for key in ("correct", "overlap"):
                        tag = prefix + trim + key
                        row[tag + "_f1"] = 200 * v[tag] / den
                row[prefix + "source_f1"] = (
                    200
                    * v[prefix + "located"]
                    / max(v[prefix + "offered"] + totals["long_gold"], 1)
                )
            report.append(row)
    return report


def fractions(values):
    return 200 * values[..., 2:] / np.maximum(values[..., :2].sum(-1, keepdims=True), 1.0e-12)


def qa_scores(part, sizes, qa, raw, draws=DRAWS):
    results, paired = [], []
    point = fractions(qa[:, :, FEATURES])
    trials = fractions(cluster_boot(raw, sizes, draws=draws))
    direct = np.array([not k.endswith(("_half", "_strong")) for k in METHODS] * 2)
    for i, method in enumerate(ACTIONS):
        for j, key in enumerate(TASKS):
            n, eligible, given, good, false, partial, literal, exact, verdict, right = qa[i, j]
            wrong = given - good - false
            missed = eligible - given + false
            refused = n - eligible - false
            check(0 <= good <= partial <= min(eligible, given) + 1e-10)
            check(min(wrong, missed, refused) >= 0 and good + wrong + missed + false + refused == n)
            results.append(
                dict(
                    part=part,
                    name=method,
                    task=key,
                    primary=int(i == A and j != 2),
                    direct=int(direct[i]),
                    n=int(n),
                    eligible=int(eligible),
                    given=int(given),
                    good=int(good),
                    wrong=int(wrong),
                    missed=int(missed),
                    false=int(false),
                    refused=int(refused),
                    literal=int(literal),
                    exact=int(exact),
                    verdict=int(verdict),
                    right=int(right),
                    partial=partial,
                    exact_f1=point[i, j, 0],
                    overlap_f1=point[i, j, 1],
                    accuracy=100 * (good + refused) / n,
                )
            )
    for k, metric in enumerate(("exact", "overlap")):
        for j, t in enumerate(TASKS):
            if k and j == 0:
                continue
            twin = ACTIONS.index("trained_field_independent")
            menus = {
                "original": [(ANSWER, j)],
                "independent": [(twin, j)],
                "direct": [(i, j) for i in np.flatnonzero(direct)],
                "all": [(i, j) for i in range(len(ACTIONS)) if i != A],
            }
            if j == 1:
                menus["direct_trim"] = [(i, b) for i in np.flatnonzero(direct) for b in (1, 2)]
                menus["all_trim"] = [
                    (i, b) for i in range(len(ACTIONS)) for b in (1, 2) if (i, b) != (A, j)
                ]
                menus["same_trim"] = [(A, 2)]
            for group, options in menus.items():
                aa, bb = map(np.asarray, zip(*options, strict=True))
                i, b = options[int(point[aa, bb, k].argmax())]
                diff = trials[:, A, j, k] - trials[:, aa, bb, k].max(1)
                mine, ref = point[A, j, k], point[i, b, k]
                paired.append(
                    dict(
                        part=part,
                        task=t,
                        metric=metric,
                        against=group,
                        n=int(sizes.sum()),
                        titles=len(sizes),
                        controls=len(options),
                        leader=ACTIONS[i],
                        rule=TASKS[b],
                        mine=mine,
                        rival=ref,
                        delta=mine - ref,
                        **ci(diff, 3),
                        seed=SEED,
                        draws=draws,
                    )
                )
    return results, paired
