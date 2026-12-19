"""Portable analysis. Reopen only anonymous per-request receipts and prior aggregates."""

import sys

import numpy as np

from src.data import RESULTS
from src.novel_control_data import CAPS, check, stamp
from src.novel_control_grade import (
    champion,
    contrast,
    eligible,
    groups,
    resample,
    titles,
)
from src.novel_control_place import ARCHIVE, CANONICAL
from src.velocity_store import check_seals

from .novel_control_inputs import emit, rows

EXPECTED = {"primary": (1861, 19), "all": (1953, 20), "four": (480, 19), "four_all": (509, 20)}


def verify(panel, stage):
    n = len(panel["labels"])
    check(len(panel["book"]) == 1953 and len(np.unique(panel["book"])) == 20)
    check(panel["hits"].shape == panel["used"].shape == panel["count"].shape)
    check(panel["hits"].shape == (1953, n, panel["limit"].shape[1]))
    check((panel["required"] >= 1).all() and (panel["required"] <= 4).all())
    if stage in ARCHIVE:
        for k in ("hits", "used", "count"):
            check((np.diff(panel[k].astype("i"), axis=2) >= 0).all())
        check((panel["limit"] == np.asarray(CAPS[stage])).all())
    for k, m in eligible(panel).items():
        check(
            (int(m.sum()), len(np.unique(panel["book"][m]))) == EXPECTED[k],
            k,
            int(m.sum()),
            len(np.unique(panel["book"][m])),
        )
    if stage == "long":
        # Independent digest from the historical counts, excluding private source offsets.
        # The raw grading step also compares every entry directly before saving a panel.
        i = list(panel["labels"]).index(CANONICAL)
        fields = dict(
            book=panel["book"],
            elig=panel["eligible"],
            req=panel["required"],
            hits=panel["hits"][:, i],
            used=panel["used"][:, i],
            ceiling=panel["ceiling"],
        )
        check(
            stamp({k: v.astype("<i4") for k, v in fields.items()})
            == "eaa24f68d3945644e861aa9cc8b418576c54970c3d52110ff1b0802ffaed21c4"
        )


def avg_last(x):
    return np.concatenate([x, x.mean(axis=-1, keepdims=True)], axis=-1) if x.shape[-1] > 1 else x


def summaries(panel, stage):
    verify(panel, stage)
    labels, category = panel["labels"], panel["groups"]
    pools = groups(labels, category)
    full = []
    winners = []
    effects = []
    ceiling = []
    if stage in ARCHIVE:
        axes = (*CAPS[stage], "mean")
    else:
        axes = ("matched",)
    historical = list(labels).index(CANONICAL)
    for name, m in eligible(panel).items():
        ids, per, indiv = titles(panel, m)
        n = len(ids)
        draws = resample(n)
        total = int(m.sum())
        measures = {k: avg_last(v) for k, v in per.items()}
        single = {k: avg_last(v) for k, v in indiv.items()}
        macro = {k: v.mean(0) for k, v in measures.items()}
        obs = panel["book"][m]
        need = panel["required"][m]
        upper = panel["ceiling"][m]
        upper_ok = upper == need[:, None]
        visible = (panel["hits"][m] == need[:, None, None]).sum(axis=0)
        for j, key in enumerate(axes):
            detail = dict(schedule=stage, group=name, cap=key, n=total, books=n)
            if key != "mean":
                ceiling.append(
                    dict(
                        **detail,
                        all_fit=int(upper_ok[:, j].sum()),
                        possible=upper_ok[:, j].mean(),
                        possible_macro=np.mean([upper_ok[obs == b, j].mean() for b in ids]),
                        mean_budget=panel["limit"][m, j].mean(),
                        lowest=int(panel["limit"][m, j].min()),
                        highest=int(panel["limit"][m, j].max()),
                    )
                )
            if name == "primary":
                for i, label in enumerate(labels):
                    full.append(
                        dict(
                            **detail,
                            rule=label,
                            method_group=category[i],
                            count=int(visible[i, j]) if key != "mean" else "",
                            **{k: v[i, j] for k, v in macro.items()},
                            micro_complete=single["complete"][i, j],
                            micro_fraction=single["fraction"][i, j],
                        )
                    )
            for metric in ("complete", "fraction"):
                values = draws @ measures[metric][:, :, j]
                selected = {k: champion(values, v, labels) for k, v in pools.items()}
                for k, choice in selected.items():
                    i = list(labels).index(choice[0])
                    winners.append(
                        dict(
                            **detail,
                            metric=metric,
                            selection=k,
                            menu=len(pools[k]),
                            rule=choice[0],
                            macro=choice[1][0],
                            micro=single[metric][i, j],
                            mean_used=macro["used"][i, j],
                            count=int(visible[i, j])
                            if key != "mean" and metric == "complete"
                            else "",
                        )
                    )
                for a in ("original", "share"):
                    for b in pools:
                        if b in ("original", "share"):
                            continue
                        effects.append(
                            dict(
                                **detail,
                                metric=metric,
                                candidate=a,
                                opponent=b,
                                candidate_size=len(pools[a]),
                                opponent_size=len(pools[b]),
                                **contrast(selected[a], selected[b], panel["limit"].shape[1]),
                            )
                        )
                del values
        check(historical == int(pools["original"][0]))
    return dict(policies=full, winners=winners, effects=effects, limits=ceiling)


def previous(out):
    old = {
        (r["group"], int(r["limit"])): r
        for r in rows("window_evidence")
        if r["method"] == "separate"
    }
    for r in out["winners"]:
        if r["selection"] == "original" and r["schedule"] == "long" and r["group"] != "four_all":
            q = old[r["group"], 0 if r["cap"] == "mean" else r["cap"]]
            for label, k in (("macro", ""), ("micro", "micro_")):
                check(abs(r[label] - float(q[k + r["metric"]])) < 1e-10, r)


def run(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals("NOVEL-CONTROLS-PANELS", "NOVEL-CONTROLS-ANALYSIS")
    if mode != "export":
        check_seals("NOVEL-CONTROLS-RESULTS")
    out = {}
    for stage in ARCHIVE:
        with np.load(RESULTS / f"novel_controls_{stage}.npz", allow_pickle=False) as z:
            r = summaries(dict(z), stage)
        for k, v in r.items():
            out.setdefault(k, []).extend(v)
    previous(out)
    for k, v in out.items():
        emit(k, v, mode)
        print(mode, k, len(v), flush=True)
    for r in out["effects"]:
        if (
            r["metric"] == "complete"
            and r["candidate"] == "original"
            and r["opponent"] == "all_direct"
            and r["group"] == "primary"
        ):
            print(
                r["schedule"],
                r["cap"],
                r["second"],
                *(round(float(r[k]), 4) for k in ("first_pct", "second_pct", "lo_pp", "hi_pp")),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1])
