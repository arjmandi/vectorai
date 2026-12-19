"""Explore the effect of paying for reviews while keeping the ability to keep reading."""

import sys

import numpy as np

from src.data import RESULTS
from src.novel_control_data import CAPS, check
from src.novel_control_grade import champion, contrast, eligible, resample, titles
from src.novel_control_place import ARCHIVE, CANONICAL
from src.novel_control_tail import WINNER
from src.velocity_store import check_seals

from .novel_control_inputs import emit, rows
from .novel_control_report import avg_last, verify


def panel(tag):
    with np.load(RESULTS / f"novel_controls_{tag}.npz", allow_pickle=False) as z:
        return dict(z)


def join(a, b):
    out = {}
    for k in a:
        if k in ("hits", "used", "count"):
            out[k] = np.concatenate([a[k], b[k]], axis=1)
        elif k in ("labels", "groups"):
            out[k] = np.concatenate([a[k], b[k]])
        else:
            check(np.array_equal(a[k], b[k]), k)
            out[k] = a[k]
    check(len(set(out["labels"])) == len(out["labels"]))
    return out


def reference():
    data = panel("tail_independent")
    old = [
        r
        for r in rows("completion_words_test")
        if r["method"] == "full_large/fill_1" and r["cap"] == "1024"
    ]
    check(len(old) == 2 and np.all(data["limit"] == 1024))
    report = []
    for r in old:
        pop = "primary" if r["subset"] == "primary" else "four"
        mask = eligible(data)[pop]
        ids, macro, _ = titles(data, mask)
        check(len(ids) == int(r["books"]) and int(mask.sum()) == int(r["n"]))
        for key, metric in (
            ("full", "complete"),
            ("fraction", "fraction"),
            ("any", "any"),
            ("words", "used"),
            ("shown", "paragraphs"),
        ):
            before = float(r[key])
            after = macro[metric].mean()
            check(abs(before - after) < 1e-8, r["subset"], key, before, after)
            report.append(
                dict(group=pop, metric=metric, original=before, recomputed=after, n=int(mask.sum()))
            )
    return report


def pools(labels, part):
    check(len(labels) == len(part) == len(set(labels)))

    def label(name):
        return labels == name

    picks = dict(
        original=label(CANONICAL),
        tuned=part == "share",
        prior=label(WINNER),
        # Earlier approaches that did not have a costly second look or local propagation from FRAGMENTS.
        original_tree=label("tree_cost"),
        other_legacy=np.isin(part, ["common", "full", "role512", "cross32"]),
        same_cheap=np.isin(part, ["common", "base_free"]),
        appended=np.isin(part, ["tail_free", "tail_paid"]),
        shared_unreviewed=np.isin(part, ["common", "base_free", "field_free", "tail_free"]),
        paid_plain=np.isin(part, ["base_paid", "tail_paid"]),
        paid_local=part == "field_paid",
        all_plain=~np.isin(part, ["share", "field_free", "field_paid", "blocks"]),
        all_others=~np.isin(part, ["share", "blocks"]),
    )
    check(all(v.any() for v in picks.values()))
    return {k: np.flatnonzero(v) for k, v in picks.items()}


def report(tag, data):
    verify(data, tag)
    labels, part = data["labels"], data["groups"]
    options = pools(labels, part)
    out, top = [], []
    for name, m in eligible(data).items():
        ids, macro, micro = titles(data, m)
        weights = resample(len(ids))
        hits = (data["hits"][m] == data["required"][m, None, None]).sum(axis=0)
        sizes = avg_last(macro["used"].mean(axis=0))
        for metric in ("complete", "fraction"):
            observations = avg_last(macro[metric])
            overall = avg_last(micro[metric])
            for j, cap in enumerate((*CAPS[tag], "mean")):
                desc = dict(
                    schedule=tag, group=name, n=int(m.sum()), books=len(ids), metric=metric, cap=cap
                )
                rate = weights @ observations[:, :, j]
                best = {k: champion(rate, idx, labels) for k, idx in options.items()}
                for k, win in best.items():
                    i = int(np.flatnonzero(labels == win[0])[0])
                    top.append(
                        dict(
                            **desc,
                            menu=k,
                            settings=len(options[k]),
                            rule=win[0],
                            macro=win[1][0],
                            micro=overall[i, j],
                            mean_used=sizes[i, j],
                            count=int(hits[i, j]) if metric == "complete" and cap != "mean" else "",
                        )
                    )
                for a in ("original", "tuned"):
                    for b in best:
                        if b in ("original", "tuned"):
                            continue
                        out.append(
                            dict(
                                **desc,
                                candidate=a,
                                opponent=b,
                                **contrast(best[a], best[b], len(CAPS[tag])),
                            )
                        )
                del rate
    return top, out


def run(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals("NOVEL-CONTROLS-PANELS", "NOVEL-CONTROLS-TAIL-PANELS", "NOVEL-CONTROLS-EXTENDED")
    if mode != "export":
        check_seals("NOVEL-CONTROLS-CHECKS")
    emit("replication", reference(), mode)
    top = []
    out = []
    for stage in ARCHIVE:
        data = join(panel(stage), panel("tail_" + stage))
        a, b = report(stage, data)
        top.extend(a)
        out.extend(b)
    emit("extra_winners", top, mode)
    emit("extra_effects", out, mode)
    for r in out:
        if (
            r["group"] == "primary"
            and r["candidate"] == "original"
            and r["opponent"] == "all_others"
            and r["metric"] == "complete"
        ):
            print(
                mode,
                r["schedule"],
                r["cap"],
                r["second"],
                *(round(float(r[k]), 4) for k in ("first_pct", "second_pct", "lo_pp", "hi_pp")),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1])
