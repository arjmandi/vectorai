"""Independent choices at every width, direct and matched path rivals, and support checks."""

import numpy as np

from . import saffron
from . import tarragon_labels as old
from .caraway_stats import DRAWS, SEED, ci, cluster_boot, group_ids, ordered
from .guten import WIDTHS, check
from .tarragon_stats import PANELS, SIZES


def pack(stream, part, flags):
    panels = PANELS[part]
    data = dict(flags)
    count = []
    marked = []
    subject = []
    for j, (title, seen, sizes, out, upper, legacy) in enumerate(stream):
        if j == 0:
            metrics = tuple(out)
            bounds = tuple(upper)
            data["metrics"] = np.asarray(metrics)
            data["limits"] = np.asarray(bounds)
        check(tuple(out) == metrics and tuple(upper) == bounds)
        y = np.stack([out[k] for k in metrics])
        check(y.shape == (len(metrics), len(flags["names"]), 3))
        v = np.stack([upper[k] for k in bounds])
        fields = [out[k].ravel() for k in ("text", "long", "both", "correct", "located")]
        row = np.r_[sizes, legacy.ravel(), *fields, v.ravel()].astype("i1")
        subject.append(title)
        marked.append(seen)
        count.append(row)
        for k in panels if part == "val" else (panels[0], panels[1] if seen else panels[2]):
            if k + "_sum" not in data:
                data[k + "_sum"] = np.zeros_like(y, dtype="d")
            data[k + "_sum"] += y
        if (j + 1) % 500 == 0:
            print(part, j + 1, flush=True)
    check((len(subject), len(set(subject))) == SIZES[part])
    flags = np.asarray(marked, bool)
    titles = np.asarray(subject)
    count = np.stack(count)
    for k, use in zip(panels, (np.ones(len(titles), bool), flags, ~flags), strict=False):
        ids = group_ids(titles[use])
        x = np.zeros((int(ids.max()) + 1, count.shape[1]), "i2")
        np.add.at(x, ids, count[use])
        check(np.array_equal(x.sum(0), count[use].sum(0)))
        data[k + "_counts"] = ordered(x)
    return data


def open_panel(data, k):
    x = data[k + "_counts"]
    n = x[:, 0]
    totals = dict(zip(old.BASE, x[:, :4].sum(0).tolist(), strict=True))
    start = 4
    fields = {}
    for key in ("earlier", "text", "long", "both", "correct", "located", "limits"):
        d = (
            len(old.NAMES)
            if key == "earlier"
            else len(data["limits"] if key == "limits" else data["names"])
        )
        fields[key] = x[:, start : start + 3 * d].reshape(len(x), d, 3)
        start += 3 * d
    check(start == x.shape[1] and np.all(x >= 0))
    metrics = dict(zip(data["metrics"], data[k + "_sum"], strict=True))
    for name in ("text", "long", "both", "correct", "located"):
        check(np.array_equal(metrics[name], fields[name].sum(0)))
        check(np.all(fields[name] <= n[:, None, None]))
    return n, totals, fields, metrics


def describe(data, k):
    n, totals, fields, metrics = open_panel(data, k)
    out = []
    for i, name in enumerate(data["names"]):
        flags = {t: int(data[t][i]) for t in ("direct", "nested", "wide", "safe", "limited")}
        for j, width in enumerate(WIDTHS):
            m = {u: float(w[i, j]) for u, w in metrics.items()}
            out.append(
                dict(
                    part=k,
                    name=name,
                    width=width,
                    **flags,
                    titles=len(n),
                    **totals,
                    **m,
                    coverage=100 * m["text"] / n.sum(),
                    f1=200 * m["correct"] / max(1, totals["short_gold"] + m["given"]),
                    source_f1=200 * m["located"] / max(1, totals["long_gold"] + m["offered"]),
                )
            )
    return out


def rows(k, n, names, draws, x, target, groups, metric):
    pos = x.sum(0) * 100 / n.sum()
    matrix = x.reshape(len(x), -1)
    columns = {}
    selected = []
    ix = []
    for j, col in enumerate(matrix.T):
        t = col.tobytes()
        if t not in columns:
            columns[t] = len(columns)
            selected.append(j)
        ix.append(columns[t])
    ix = np.asarray(ix).reshape(len(names), 3)
    del columns
    trials = cluster_boot(matrix[:, selected], n, draws=draws)
    trials *= 100.0
    out = []
    for tag, group in groups.items():
        opt = np.asarray(group, "i")
        check(len(opt) > 0)
        leader = opt[pos[opt].argmax(0)]
        single = opt[pos[opt].mean(1).argmax()]
        env = np.zeros((draws, 3))
        best = np.zeros(draws)
        for i in range(0, len(opt), 32):
            z = trials[:, ix[opt[i : i + 32]]]
            env = np.maximum(env, z.max(1))
            best = np.maximum(best, z.mean(2).max(1))
        for design, h in target.items():
            raw = trials[:, ix[h]]
            for j, label in enumerate((*map(str, WIDTHS), "mean", "fixed")):
                if j < 3:
                    mine, rival, who = pos[h, j], pos[leader[j], j], names[leader[j]]
                    delta = raw[:, j] - env[:, j]
                elif j == 3:
                    mine, rival, who = pos[h].mean(), pos[opt].max(0).mean(), "per_width"
                    delta = (raw - env).mean(1)
                else:
                    mine, rival, who = pos[h].mean(), pos[single].mean(), names[single]
                    delta = raw.mean(1) - best
                out.append(
                    dict(
                        part=k,
                        metric=metric,
                        design=design,
                        name=names[h],
                        width=label,
                        against=tag,
                        leader=who,
                        n=int(n.sum()),
                        titles=len(n),
                        controls=len(opt),
                        patterns=len(selected),
                        mine=mine,
                        rival=rival,
                        delta=mine - rival,
                        **ci(delta, 3),
                        seed=SEED,
                        draws=draws,
                    )
                )
    return out


def paired(data, k, draws=DRAWS):
    n, _, fields, _ = open_panel(data, k)
    ref = list(data["names"])
    methods = {"primary": saffron.PRIMARY, "fixed": saffron.FIXED}
    choice = {t: ref.index(key) for t, key in methods.items()}
    direct = data["direct"]
    safe = data["safe"] & data["nested"]
    matched = direct & safe
    same = dict(
        commitment=[0],
        direct_score=np.flatnonzero(direct),
        matched_score=np.flatnonzero(matched),
        fit=[ref.index("fit_direct_0_text_all_keep")],
        one=[ref.index("full_one_all_keep")],
        wide=[ref.index("fit_expanded_0_text_wide_keep")],
        pointer=[ref.index("fit_expanded_0_text_pointer_keep")],
        free=[ref.index("fit_expanded_0_text_free_free")],
    )
    out = []
    for metric in ("long", "both", "correct", "located"):
        out.extend(rows(k, n, ref, draws, fields[metric], choice, same, metric))
    b = len(old.NAMES)
    names = list(old.NAMES) + ref + list(data["limits"])
    groups = {t: np.asarray(u) + b for t, u in same.items()}
    olddirect = old.DIRECT & old.LIMIT
    groups.update(
        earlier=np.flatnonzero(olddirect),
        direct=np.flatnonzero(np.r_[olddirect, direct]),
        matched=np.flatnonzero(
            np.r_[olddirect & old.KEEP & old.WIDE, direct & data["wide"] & data["nested"]]
        ),
        six_direct=np.flatnonzero(np.r_[old.DIRECT, direct]),
        previous_all=np.flatnonzero(old.LIMIT),
        restricted=np.flatnonzero(data["limited"]) + b,
    )
    for name in data["limits"]:
        groups[name] = [names.index(name)]
    x = np.concatenate([fields[t] for t in ("earlier", "text", "limits")], 1)
    out.extend(rows(k, n, names, draws, x, {t: b + i for t, i in choice.items()}, groups, "text"))
    return out
