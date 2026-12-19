"""Whole edit groups, nested survival and a separately reselected rival in each draw."""

import numpy as np

from .clover import SIZES, Policy
from .clover_compare import panel, weights
from .clover_grade import METRICS, TRAJECTORY, verify
from .guten import check
from .lilac import structure
from .lilac_grade import DRAWS, SEED, normalized
from .myrtle import labels
from .myrtle_data import MODE

READERS = ("frozen", *MODE)
METHODS = tuple(Policy("myrtle", k, "adapter", "logits", "argmax", 1) for k in READERS)


def transitions(raw, votes):
    """Distinguish correct response changes from two different wrong answers."""
    code = labels(raw)
    answer = np.array([normalized(v["label"]) for v in raw])
    groups = structure(raw)
    out = []
    for slot, edit in enumerate(METRICS[4:], 1):
        a, b = np.array([(z[0], z[slot]) for z in groups.values() if 0 in z and slot in z]).T
        different = answer[a] != answer[b]
        correct = (votes[a] == code[a, None, None]) & (votes[b] == code[b, None, None])
        changed = votes[a] != votes[b]
        check(not (correct & (changed != different[:, None, None])).any())
        for goal in (False, True):
            take = different == goal
            for i, k in enumerate(SIZES):
                for j, name in enumerate(READERS):
                    ok = correct[take, i, j]
                    shift = changed[take, i, j]
                    out.append(
                        dict(
                            edit=edit,
                            should_change=int(goal),
                            width=k,
                            name=name,
                            n=int(take.sum()),
                            changed=int(shift.sum()),
                            correct=int(ok.sum()),
                            right_change_only=int(((shift == goal) & ~ok).sum()),
                            failed=int((shift != goal).sum()),
                        )
                    )
    return out


def joined(reports):
    names = []
    keep = None
    for ps, d in reports:
        verify(d)
        check(len(ps) == d["values"].shape[2])
        names.extend([p.model + "_" + p.name for p in ps])
        if keep is None:
            keep = d["count"]
        check(np.array_equal(keep, d["count"]) and d["open"] == reports[0][1]["open"])
    check(len(set(names)) == len(names))
    return names, keep


def comparisons(reports, draws=DRAWS):
    names, base = joined(reports)
    w = weights(len(base), draws)
    index = {k: names.index("myrtle_" + k) for k in READERS}
    earlier = [i for i, n in enumerate(names) if not n.startswith("myrtle_")]
    rows = []

    def stream(metric, x, count, kind):
        values = panel(x, count, w)
        check(values.shape == (draws + 1, x.shape[1], len(names)))
        for target in ("joint", "ordinary", "shuffle"):
            j = index[target]
            controls = {k: [i] for k, i in index.items() if k != target}
            controls["matched"] = [i for i in index.values() if i != j]
            controls["previous"] = earlier
            controls["all"] = [i for i in range(len(names)) if i != j]
            for group, rivals in controls.items():
                if not rivals:
                    continue
                candidate = values[:, :, j]
                best = np.max(values[:, :, rivals], axis=2)
                lead = np.array(rivals)[values[0][:, rivals].argmax(1)]
                diff = candidate - best
                tags = ["through"] if kind == "through" else [*SIZES, "mean", "worst"]
                for i, width in enumerate(tags):
                    if width == "mean":
                        gain = diff[:, 1:].mean(1)
                        a, b = candidate[0, 1:].mean(), best[0, 1:].mean()
                        leader = "per_width"
                    elif width == "worst":
                        gain = diff[:, 1:].min(1)
                        h = 1 + int(np.argmin(diff[0, 1:]))
                        a, b = candidate[0, h], best[0, h]
                        leader = str(SIZES[h]) + "_" + names[lead[h]]
                    else:
                        gain = diff[:, i]
                        a, b = candidate[0, i], best[0, i]
                        leader = names[lead[i]]
                    lo, hi = np.quantile(gain[1:], [0.025, 0.975])
                    check(np.isclose(a - b, gain[0]))
                    rows.append(
                        dict(
                            target=target,
                            against=group,
                            metric=metric,
                            width=width,
                            leader=leader,
                            controls=len(rivals),
                            clusters=len(base),
                            n=int(count.sum()),
                            mine=a,
                            rival=b,
                            delta=gain[0],
                            lo=lo,
                            hi=hi,
                            seed=SEED,
                            draws=draws,
                        )
                    )

    for j, k in enumerate(METRICS):
        x = np.concatenate([d["values"][..., j] for _, d in reports], axis=2)
        stream(k, x, base[:, j], "width")
    for j, k in enumerate(TRAJECTORY):
        x = np.concatenate([d["all_three"][:, :, j] for _, d in reports], axis=1)
        stream(k, x[:, None, :], base[:, (0, 2, 3)[j]], "through")
    return rows
