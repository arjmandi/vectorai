"""Public numerical replay for word- and token-priced evidence completion."""

import sys

import numpy as np

from src.novel_bge_place import STAGES
from src.novel_control_data import CAPS, check
from src.novel_control_grade import champion, contrast, eligible, resample, titles
from src.novel_control_place import ARCHIVE, CANONICAL, EXTERNAL
from src.velocity_store import check_seals

from .novel_control_extended import join, panel
from .novel_control_inputs import emit
from .novel_control_report import avg_last, verify


def menus(data, stage):
    labels = data["labels"]
    g = data["groups"]
    check(len(labels) == len(g) == len(set(labels)))

    def label(name):
        return labels == name

    large = np.array(
        [k.startswith(("book_large_", "pool_large_")) and "fusion" not in k for k in labels]
    )
    base = np.array([k.startswith("book_") for k in labels])
    choices = dict(
        original=label(CANONICAL),
        tuned=g == "share",
        bm25=label("book_bm_raw"),
        small=label("book_dense_raw"),
        late=label("book_late_raw"),
        full_large=large & base,
        large=large,
        common_large=large & (g == "common"),
        other_free=np.isin(g, ["common", "full", "base_free", "tail_free"]),
        all_plain=~np.isin(g, ["share", "field_free", "field_paid", "blocks"]),
        all_others=~np.isin(g, ["share", "blocks"]),
    )
    for tag in EXTERNAL:
        choices["large_" + tag] = label("book_large_" + tag + "_raw")
    if stage not in ARCHIVE:
        choices["blocks"] = label("blocks_" + stage)
        check(np.sum(g == "blocks") == 1 and len(labels) == 209)
    else:
        check(len(labels) == 446 and not (g == "blocks").any())
    check(all(np.any(v) for v in choices.values()) and choices["large"].sum() == 48)
    return {name: np.flatnonzero(x) for name, x in choices.items()}


def contrasts(stage):
    pairs = [
        ("original", c)
        for c in (
            "tuned",
            "bm25",
            "small",
            "late",
            "large_instruct",
            "full_large",
            "common_large",
            "large",
            "other_free",
            "all_plain",
            "all_others",
        )
    ]
    pairs.extend(("tuned", c) for c in ("large", "all_plain", "all_others"))
    if stage not in ARCHIVE:
        pairs.extend(
            (c, "blocks")
            for c in (
                "original",
                "tuned",
                "large_" + stage,
                "full_large",
                "large",
                "small",
                "bm25",
                "all_others",
            )
        )
    return pairs


def summary(data, stage):
    verify(data, stage)
    opts = menus(data, stage)
    labels = data["labels"]
    lengths = CAPS[stage] if stage in ARCHIVE else ("matched",)
    names = (*lengths, "mean") if len(lengths) > 1 else lengths
    top = []
    effects = []
    for group, mask in eligible(data).items():
        ids, macro, micro = titles(data, mask)
        weights = resample(len(ids))
        complete = data["hits"][mask] == data["required"][mask, None, None]
        totals = complete.sum(axis=0)
        feasible = (data["ceiling"][mask] == data["required"][mask, None]).sum(axis=0)
        cost = avg_last(macro["used"].mean(axis=0))
        pieces = avg_last(macro["paragraphs"].mean(axis=0))
        for metric in ("complete", "fraction", "any"):
            x = avg_last(macro[metric])
            overall = avg_last(micro[metric])
            for j, cap in enumerate(names):
                desc = dict(
                    schedule=stage,
                    unit="word" if stage in ARCHIVE else "wordpiece",
                    group=group,
                    n=int(mask.sum()),
                    books=len(ids),
                    metric=metric,
                    cap=cap,
                )
                rate = weights @ np.ascontiguousarray(x[:, :, j])
                best = {k: champion(rate, i, labels) for k, i in opts.items()}
                for k, win in best.items():
                    pos = int(np.flatnonzero(labels == win[0])[0])
                    top.append(
                        dict(
                            **desc,
                            menu=k,
                            settings=len(opts[k]),
                            rule=win[0],
                            macro=win[1][0],
                            micro=overall[pos, j],
                            mean_used=cost[pos, j],
                            segments=pieces[pos, j],
                            count=int(totals[pos, j])
                            if metric == "complete" and cap != "mean"
                            else "",
                            possible=int(feasible[j])
                            if metric == "complete" and cap != "mean"
                            else "",
                        )
                    )
                for a, b in contrasts(stage):
                    effects.append(
                        dict(
                            **desc,
                            candidate=a,
                            opponent=b,
                            **contrast(best[a], best[b], len(lengths)),
                        )
                    )
                del rate
    return top, effects


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "NOVEL-BGE-ANALYSIS",
        "NOVEL-BGE-PANELS",
        "NOVEL-CONTROLS-TAIL-PANELS",
        "NOVEL-CONTROLS-ANALYSIS",
    )
    if act != "export":
        check_seals("NOVEL-BGE-RESULTS")
    winners = []
    effects = []
    for k in STAGES:
        data = panel("bge_" + k)
        if k in ARCHIVE:
            data = join(data, panel("tail_" + k))
        win, tests = summary(data, k)
        winners += win
        effects += tests
        print(act, k, len(win), len(tests), flush=True)
    emit("bge_winners", winners, act)
    emit("bge_contrasts", effects, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
