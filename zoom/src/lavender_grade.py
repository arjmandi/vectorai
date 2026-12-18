"""Independent group, individual and survival comparisons with a frozen-answer check."""

import numpy as np

from .clover import SIZES
from .clover_compare import panel, weights
from .clover_grade import METRICS, TRAJECTORY
from .guten import check
from .lavender_fit import SINGLE
from .lilac import structure
from .lilac_grade import DRAWS, SEED, normalized
from .myrtle import labels
from .myrtle_grade import joined


def changes(raw, votes, decisions):
    t = labels(raw)
    answer = np.asarray([normalized(r["label"]) for r in raw])
    groups = structure(raw)
    out = []
    for slot, edit in enumerate(METRICS[4:], 1):
        a, b = np.array([(z[0], z[slot]) for z in groups.values() if 0 in z and slot in z]).T
        different = answer[a] != answer[b]
        for k, name in enumerate(SIZES):
            for target, j in decisions.items():
                correct = (votes[a, k, j] == t[a]) & (votes[b, k, j] == t[b])
                flip = votes[a, k, j] != votes[b, k, j]
                check(not (correct & (flip != different)).any())
                for goal in (False, True):
                    use = different == goal
                    out.append(
                        dict(
                            edit=edit,
                            should_change=int(goal),
                            width=name,
                            target=target,
                            n=int(use.sum()),
                            changed=int(flip[use].sum()),
                            correct=int(correct[use].sum()),
                            right_change_only=int(((flip[use] == goal) & ~correct[use]).sum()),
                            failed=int((flip[use] != goal).sum()),
                        )
                    )
    return out


def pools(reports, chosen):
    labels = [p for ps, _ in reports for p in ps]
    a = reports[0][0]
    outside = list(range(len(a), len(labels)))

    def indices(keep):
        return [i for i, z in enumerate(a) if keep(z)]

    classic = indices(lambda t: t.kind not in ("joint", "shuffle") and t.signal == "read")
    single = indices(lambda t: t.family in SINGLE and t.signal == "read")
    hold = indices(lambda t: t.signal == "keep")
    joint = indices(lambda t: t.kind == "joint" and t.signal == "read")
    dec = {z["group"]: int(z["index"]) for z in chosen}
    check(all(a[int(z["index"])].name == z["name"] for z in chosen))
    check(dec["joint"] in joint and dec["direct"] in classic)
    families = dict(
        previous=outside,
        ordinary=classic,
        conventional=indices(lambda t: t.signal == "read" and t.kind != "joint"),
        combined=outside + classic,
        single=outside + single,
        keep=hold,
        all_direct=outside + classic + [i for i in hold if a[i].kind not in ("joint", "shuffle")],
        every_other_loss=outside + indices(lambda t: t.kind != "joint"),
        coupled=joint,
        regrouped=indices(lambda t: t.kind == "shuffle" and t.signal == "read"),
        held_direct=[dec["direct"]],
        held_joint=[dec["joint"]],
    )
    for key in ("joint", "direct", "single", "shuffle"):
        dec[key + "_keep"] = dec[key] + len(a) // 2
    return dec, families


def record(target, against, metric, names, values, j, mask, rival, pool, counts, draws, trajectory):
    left = values[:, :, j]
    gap = left - rival
    result = []
    for i, k in enumerate(["through"] if trajectory else [*SIZES, "mean", "worst"]):
        if k == "mean":
            score = gap[:, 1:].mean(1)
            a, b = left[0, 1:].mean(), rival[0, 1:].mean()
            leader = "per_width"
        else:
            place = 1 + int(np.argmin(gap[0, 1:])) if k == "worst" else i
            score = gap[:, 1:].min(1) if k == "worst" else gap[:, i]
            a, b = left[0, place], rival[0, place]
            leader = names[int(mask[place])]
        lo, hi = np.quantile(score[1:], [0.025, 0.975])
        check(abs(a - b - score[0]) < 1e-10)
        result.append(
            dict(
                target=target,
                name=names[j],
                against=against,
                metric=metric,
                width=k,
                leader=leader,
                controls=len(pool),
                clusters=len(counts),
                n=int(counts.sum()),
                mine=a,
                rival=b,
                delta=score[0],
                lo=lo,
                hi=hi,
                seed=SEED,
                draws=draws,
            )
        )
    return result


def compare(reports, chosen, draws=DRAWS):
    names, base = joined(reports)
    w = weights(len(base), draws)
    dec, groups = pools(reports, chosen)
    out = []

    def stream(metric, x, count, through):
        values = panel(x, count, w)
        for key, pool in groups.items():
            leading = np.array(pool)[values[0][:, pool].argmax(1)]
            rival = np.max(values[:, :, pool], axis=2)
            for target, j in dec.items():
                if j in pool:
                    continue
                if target.startswith("form_") and key not in ("previous", "combined"):
                    continue
                if target not in ("joint", "direct") and key not in (
                    "previous",
                    "combined",
                    "held_joint",
                    "held_direct",
                ):
                    continue
                out.extend(
                    record(
                        target,
                        key,
                        metric,
                        names,
                        values,
                        j,
                        leading,
                        rival,
                        pool,
                        count,
                        draws,
                        through,
                    )
                )

    for j, key in enumerate(METRICS):
        x = np.concatenate([d["values"][..., j] for _, d in reports], axis=2)
        stream(key, x, base[:, j], False)
    for j, key in enumerate(TRAJECTORY):
        x = np.concatenate([d["all_three"][:, :, j] for _, d in reports], axis=1)
        stream(key, x[:, None, :], base[:, (0, 2, 3)[j]], True)
    return out
