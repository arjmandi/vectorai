"""Paired book resampling of accuracy and mathematical forecast guarantees."""

import numpy as np

from .acacia_decision import DIRECT, LAST, MAIN, source
from .acacia_features import PANEL
from .acacia_flow import Q
from .acacia_grade import stable
from .azalea_compare import SEED, compare, weights
from .guten import WIDTHS, check
from .sycamore_pair import distinct


def stats(d):
    pick = int(d["pick"])
    labels = d["labels"].tolist()
    src = source(pick)
    n = len(d["books"]) * 30
    den = d["counts"][..., :1].astype(float) * Q**2
    loss = d["loss"] / den
    low = d["lower"] / den
    gap = d["upper"] - d["lower"]
    upper = d["upper"] / den
    ok = stable(d["margins"], gap)
    delta = d["loss"][..., src] - d["loss"]
    rates = []
    for j, k in enumerate(labels):
        forecasts = d["changed"][..., j]
        work = d["work"][:, :, j]
        frag = {}
        for a, tag in enumerate((*map(str, WIDTHS), "path")):
            frag["certain_" + tag] = int(ok[:, :, j, a].sum())
            frag["forced_" + tag] = int((d["margins"][:, :, j, a] < 0).sum())
            frag["tied_" + tag] = int((d["margins"][:, :, j, a] == 0).sum())
        rates.append(
            dict(
                forecast=k,
                base=labels[src[j]],
                n=n,
                views=int(d["counts"][..., 0].sum()),
                changed=int(forecasts.sum()),
                affected=int((forecasts > 0).sum()),
                loss=float(loss[..., j].mean()),
                gain=float((delta[..., j] / den[..., 0]).mean()),
                wins=int((delta[..., j] > 0).sum()),
                losses=int((delta[..., j] < 0).sum()),
                promised=int((d["lower"][..., j] > 0).sum()),
                min_bound=float(low[..., j].min()),
                lower=float(low[..., j].mean()),
                upper=float(upper[..., j].mean()),
                max_gap=float((gap[..., j] / den[..., 0]).max()),
                solved=int((gap[..., j] == 0).sum()),
                iterations=int(work[..., 0].sum()),
                transfers=int(work[..., 1].sum()),
                max_columns=int(work[..., 2].max()),
                **frag,
            )
        )
    return rates


def forecast_pairs(d, w):
    labels = d["labels"].tolist()
    pick = int(d["pick"])
    src = source(pick)
    losses = d["loss"] / (d["counts"][..., :1].astype(float) * Q**2)
    raw = w @ losses.mean(1) / w.shape[1]
    result = []

    def add(j, key, ix):
        top = raw[:, ix].min(axis=1)
        gain = top - raw[:, j]
        q = np.quantile(gain[1:], [0.025, 0.975])
        result.append(
            dict(
                subject=labels[j],
                against=key,
                methods=len(ix),
                winner=labels[ix[int(raw[0, ix].argmin())]],
                n=len(d["books"]) * 30,
                loss=float(raw[0, j]),
                other=float(top[0]),
                gain=float(gain[0]),
                lo=float(q[0]),
                hi=float(q[1]),
                positive=int((gain[1:] > 0).sum()),
                seed=SEED,
                draws=len(gain) - 1,
            )
        )

    i = labels.index(LAST)
    for j, k in enumerate(labels):
        if j != i:
            add(i, k, [j])
        if j >= len(PANEL):
            add(j, "original", [int(src[j])])
    add(i, "best_original", list(range(len(PANEL))))
    add(i, "best_direct", list(range(len(DIRECT))))
    add(i, "best_other", [j for j in range(len(labels)) if j != i])
    return result


def display(d):
    names = d["methods"].tolist()
    source_idx = source(int(d["pick"]))
    n = len(d["books"]) * 30
    results = []
    for i, method in enumerate(names):
        b = int(source_idx[i // 3]) * 3 + i % 3
        for j, w in enumerate(WIDTHS):
            flags = d["hit"][:, :, i, j]
            ref = d["hit"][:, :, b, j]
            audit = d["audit"][:, :, i, j]
            lost = d["lost"][:, :, i, j - 1] if j else np.zeros(1, "i")
            results.append(
                dict(
                    method=method,
                    base=names[b],
                    width=w,
                    n=n,
                    available=int(d["available"][..., j].sum()),
                    reachable=int(d["possible"][..., j].sum()),
                    correct=int(flags.sum()),
                    throughout=int(d["hit"][:, :, i].all(-1).sum()),
                    base_correct=int(ref.sum()),
                    changed=int((d["choices"][:, :, i, j] != d["choices"][:, :, b, j]).sum()),
                    won=int((flags & ~ref).sum()),
                    lost=int((ref & ~flags).sum()),
                    regressed=int((d["hit"][:, :, i, j - 1] & ~flags).sum()) if j else 0,
                    dropped=int((lost > 0).sum()),
                    missing_words=int(lost.sum()),
                    words=int(audit[..., 0].sum()),
                    sentences=int(audit[..., 1].sum()),
                    guarded=int(audit[..., 2].sum()),
                    partial=int(audit[..., 3].sum()),
                    broken=int(audit[..., 4].sum()),
                    markers=int(audit[..., 5].sum()),
                )
            )
    return results


def contrast(d, past=None):
    labels = d["labels"].tolist()
    names = d["methods"].tolist()
    pick = int(d["pick"])
    w = weights(len(d["books"]))
    totals = d["hit"].sum(1)
    mine = totals[:, names.index(MAIN)]
    rows = []
    analysis = []
    primary = names.index(MAIN)
    shared = names.index(LAST + "__independent")
    direct = list(range(3 * len(DIRECT))) + [shared]
    original = list(range(3 * len(PANEL)))
    other = [i for i in range(len(names)) if i != primary]
    check(primary not in direct and len(set(direct)) == 43 and len(other) == 92)

    def versus(key, indices, external=None):
        opts = [names[i] for i in indices]
        z = totals[:, indices]
        if external is not None:
            before, values = external
            opts = list(before) + opts
            z = np.concatenate([values, z], axis=1)
        check(len(set(opts)) == len(opts) and MAIN not in opts)
        keep = distinct(z)
        out = compare(w, key, MAIN, mine, [opts[i] for i in keep], z[:, keep])
        for r in out:
            r["distinct"] = r["methods"]
            r["methods"] = len(opts)
        rows.extend(out)

    for i in other:
        versus(names[i], [i])
    versus("raw", original)
    versus("direct", direct)
    versus("new_other", other)
    if past is not None:
        old, scores = past
        ok = [i for i, tag in enumerate(old) if not tag.endswith(".unprotected")]
        previous = ([old[i] for i in ok], scores[:, ok])
        versus("previous", [], previous)
        versus("registered", direct, previous)
        versus("all_other", other, previous)
        versus("including_unprotected", other, past)
    # Restrict the secondary gain to the same decision rule before correction.
    # This still uses all 30 questions in every book.
    for j in range(len(labels)):
        b = int(source(pick)[j])
        for k in range(3):
            if b == j:
                continue
            src, dst = 3 * b + k, 3 * j + k
            analysis.extend(
                compare(w, names[src], names[dst], totals[:, dst], [names[src]], totals[:, [src]])
            )
    return rows, analysis
