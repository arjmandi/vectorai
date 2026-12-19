"""Classify every missed set before changing the display budget."""

import json

import numpy as np
import pandas as pd

from src.admission_proof import certificate, quotas

from .common import write
from .hop_data import titles
from .race_panel import Panel, gold
from .race_select import CHOICE, predictions

STAGES = (256, 512, 1024, 1536, 2048, 3072, 4096)


def least(sets, words, allowed=None):
    cover = {}
    for k, row in enumerate(sets):
        for i in row:
            if allowed is None or i in allowed:
                cover[i] = cover.get(i, 0) | (1 << k)
    dp = {0: 0}
    for i, mask in cover.items():
        for old, value in list(dp.items()):
            dp[old | mask] = min(dp.get(old | mask, 10**9), value + int(words[i]))
    return dp.get((1 << len(sets)) - 1, 10**9)


def classify(d, policy):
    y = gold(d.j)
    good = d.meta.aligned
    target = np.zeros(d.n, "i")
    limited = np.zeros(d.n, "i")
    multiple = np.zeros(d.n, bool)
    for i, addresses in enumerate(y["target"]):
        sets = [y["aligned"][k] for k in addresses]
        if not good[i]:
            continue
        multiple[i] = any(len(a) > 1 for a in sets)
        target[i] = least(sets, d.words)
        limited[i] = least(sets, d.words, set(d.ids[i]))
    score = predictions(d, policy)
    fee = np.ones((d.n, 1), "i")
    visible = []
    for nested in (True, False):
        show = certificate(d.cost, fee, score, score, score, STAGES, nested).show
        quotas(d.cost, STAGES, show, nested)
        counts = np.bitwise_count(np.bitwise_or.reduce(d.hit[:, None, :] * show, axis=2))
        visible.append(counts)
    locked, fresh = visible
    need = d.required[:, 0]

    def support(indices):
        hit = np.take_along_axis(d.hit, indices, axis=1)
        return np.bitwise_count(np.bitwise_or.reduce(hit, axis=1))

    seen = np.bitwise_count(np.bitwise_or.reduce(d.hit, axis=1))
    mixed = np.bitwise_count(np.bitwise_or.reduce(d.hit[:, :32], axis=1))
    promoted = support(np.argsort(-d.prior, axis=1, kind="stable")[:, :32])
    union = support(d.sel)
    future = np.take_along_axis(d.hit, np.argsort(-score, axis=1, kind="stable"), axis=1)
    first = np.argmax(future > 0, axis=1) + 1
    final = 1 + np.argmax(
        np.bitwise_count(np.bitwise_or.accumulate(future, axis=1)) == need[:, None], axis=1
    )
    for k, b in enumerate(STAGES):
        fit = target <= b
        absent = (limited > b) & fit
        possible = (limited <= b) & fit
        won = locked[:, k] == need
        ret = fresh[:, k] == need
        if np.any((won | ret) & ~possible & good):
            raise ArithmeticError("Impossible success")
        gap = possible & ~ret & ~won
        lose = ret & ~won
        flags = np.stack([~fit, absent, gap, lose, won])
        if not np.all(flags[:, good].sum(0) == 1):
            raise ArithmeticError("Miss partition failed")
        for group, mask in d.subsets.items():
            if (
                group not in ("primary", "corrected", "hop1", "hop2", "hop3", "hop4")
                or not mask.any()
            ):
                continue

            def marked(a, m=mask):
                return np.mean(a[m])

            ok = mask & (seen == need)
            yield dict(
                book=d.j,
                subset=group,
                cap=b,
                n=mask.sum(),
                needed=marked(need),
                total_cost=marked(target),
                multiple=marked(multiple),
                limited_length=marked(absent & (seen == need)),
                too_long=marked(~fit),
                absent=marked(absent),
                ranking=marked(gap),
                locked_out=marked(lose),
                locked=marked(won),
                fresh=marked(ret),
                locked_help=marked(won & ~ret),
                seen32=marked(mixed == need),
                top32=marked(promoted == need),
                seen96=marked(union == need),
                seen512=marked(seen == need),
                proposed_and_fits=marked(possible),
                first_in_8=marked((first <= 8) & (seen > 0)),
                all_in_8=marked((final <= 8) & (seen == need)),
                last_rank=np.mean(final[ok]) if ok.any() else np.nan,
                fraction=marked(locked[:, k] / need),
                count_won=(mask & won).sum(),
                count_fit=(mask & fit).sum(),
                count_can=(mask & possible).sum(),
            )


def main():
    policy = json.loads(CHOICE.read_text())["nested"]["survival"]
    records = []
    for j in titles("test"):
        records.extend(classify(Panel(j), policy))
    write("allot_sources_books", records)
    d = pd.DataFrame(records)
    counts = ["n", "count_won", "count_fit", "count_can"]
    columns = [k for k in d if k not in ("subset", "cap", "book")]
    agg = d.groupby(["subset", "cap"], as_index=False).agg(
        {k: "sum" if k in counts else "mean" for k in columns}
    )
    write("allot_sources", agg.to_dict("records"))
    assert np.allclose(agg[["too_long", "absent", "ranking", "locked_out", "locked"]].sum(1), 1)
    print(agg[agg["subset"] == "hop4"].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
