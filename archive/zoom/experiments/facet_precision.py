"""Offline accounting plus an actual timer. Input to the timer is the per-query response matrix."""

import sys
import time

import numpy as np

from src.facet_bounds import approximate, preview
from src.facets import solve, threshold

from .common import bootstrap, write
from .facet_design import CACHE, load
from .facet_resolution import BITS, CUSHION, DEPTHS, TARGETS, VIEWS, T
from .hop_data import titles


def records(part):
    archive = []
    for j in titles(part):
        with np.load(CACHE / f"precision-{j}.npz") as f:
            archive.append(dict(f, book=np.full(len(f["direct"]), j)))
    return {key: np.concatenate([a[key] for a in archive]) for key in archive[0]}


def decisions(d, typ, limits, target, count):
    ladder = np.array(limits)
    gate = d[typ + "_radii"][:, :, target, :count].min(2)
    radius = d[typ + "_bound"]
    guarantee = gate > radius + CUSHION
    tv = radius * 2 < TARGETS[target] ** 2 - CUSHION
    guarantee[:, -1] = True
    tv[:, -1] = True
    false = ~d[typ + "_exact"][:, :, :count].all(2)
    regret = d[typ + "_loss"][:, :, :count].max(2)
    wrong = false if target == 0 else regret > TARGETS[target] + 2e-9
    assert not (wrong & (guarantee | tv)).any()
    row = np.arange(len(wrong))

    def result(policy, index, stages, gate=guarantee):
        matched = ~false[row, index]
        actual = regret[row, index]
        achieved = ladder[index].astype("d")
        center, lo, hi = bootstrap(achieved, d["book"], n=2000)
        return dict(
            unit=typ,
            method=policy,
            tolerance=TARGETS[target],
            max_view=VIEWS[count - 1],
            n=len(row),
            mean=center,
            lo=lo,
            hi=hi,
            p95=np.quantile(achieved, 0.95),
            fraction=center / ladder[-1],
            passes=stages.mean(),
            certified=int(gate[row, index].sum()),
            full=int((index == len(ladder) - 1).sum()),
            wrong=int(wrong[row, index].sum()),
            exact=int(matched.sum()),
            worst=actual.max(),
            loss=actual.mean(),
            max_kl=d[typ + "_kl"][row, index].max(),
            max_residual=d["residual"].max(),
        )

    for pos, k in enumerate(ladder):
        depth = np.full(len(row), pos)
        yield result(f"fixed_{k}", depth, np.ones(len(row)))
        if k == ladder[-1]:
            continue
        fallback = np.where(guarantee[:, pos], pos, len(ladder) - 1)
        yield result(f"once_{k}", fallback, 1 + (fallback > pos))
    for label, gate in (("adaptive", guarantee), ("variation", tv)):
        for start in (0, 2, 4, 6, 8) if typ == "bits" else (0, 3, 5, 7):
            depth = start + gate[:, start:].argmax(1)
            yield result(label + "_" + str(ladder[start]), depth, depth - start + 1, gate)


def summarize(part):
    d = records(part)
    out = []
    for typ, ladder in (("bits", BITS), ("rows", DEPTHS)):
        for n in (4, 5):
            for i in range(len(TARGETS)):
                out.extend(decisions(d, typ, ladder, i, n))
    write("facet_precision_" + part, out)
    for row in out:
        if (
            row["max_view"] == 8
            and row["tolerance"] == 0.01
            and row["method"]
            in ("adaptive_8", "variation_8", "fixed_8", "fixed_10", "fixed_16", "fixed_32")
        ):
            print(
                row["unit"],
                row["method"],
                round(row["mean"], 4),
                row["wrong"],
                row["certified"],
                flush=True,
            )


def evaluate(k, prior, strategy):
    w = np.ones(k.shape[1])
    if strategy == "direct":
        result = solve(k, prior, w, temp=T, tol=1e-14)
        return np.argsort(-result.p, kind="stable")[:8], 32
    ladder = (8,) if strategy == "rounded" else (8, 32) if strategy == "fallback" else BITS[2:]
    for bits in ladder:
        if bits == 32:
            return evaluate(k, prior, "direct")
        p, radius = approximate(*preview(k, bits), prior, w, T, tol=1e-14)
        if strategy == "rounded" or threshold(p, VIEWS[:4], 0.01).min() > radius + CUSHION:
            return np.argsort(-p, kind="stable")[:8], bits
    raise AssertionError("Missing full pass")


def live(part):
    d = records(part)
    rng = np.random.default_rng(411)
    cuts = {
        "direct": "fixed_32",
        "rounded": "fixed_8",
        "fallback": "once_8",
        "adaptive": "adaptive_8",
    }
    saved = {}
    totals = []
    for j in titles(part):
        book = load(j, ["prior", "kernel"])
        # All full response matrices are local. Start with float64 inputs for the arithmetic comparison.
        pairs = list(zip(book["kernel"].astype("d"), book["prior"], strict=True))
        for name in rng.permutation(list(cuts)):
            start = time.perf_counter()
            top, bits = zip(*(evaluate(k, r, name) for k, r in pairs), strict=True)
            seconds = time.perf_counter() - start
            saved[j, name] = (np.array(bits), seconds)
            totals.append(
                dict(book=j, policy=name, n=len(bits), seconds=seconds, mean_bits=np.mean(bits))
            )
            assert np.array(top).shape == (len(pairs), 8)
    write(f"facet_timer_{part}_books", totals)
    output = []
    for name in cuts:
        durations = np.array([saved[j, name][1] for j in titles(part)])
        used = np.concatenate([saved[j, name][0] for j in titles(part)])
        expected = next(
            row for row in decisions(d, "bits", BITS, 1, 4) if row["method"] == cuts[name]
        )
        assert abs(used.mean() - expected["mean"]) < 1e-10
        bytes_used = used.sum() * 192 * 32 // 8
        extra = durations.sum() - sum(saved[j, "direct"][1] for j in titles(part))
        saved_bytes = len(used) * 32 * 192 * 32 // 8 - bytes_used
        output.append(
            dict(
                policy=name,
                n=len(used),
                seconds=durations.sum(),
                bytes=bytes_used,
                microseconds=durations.sum() / len(used) * 1e6,
                seconds_extra=extra,
                ideal_break_mbit=saved_bytes * 8 / extra / 1e6 if extra > 0 else "",
                certified=expected["certified"] if name != "rounded" else 0,
                failures=expected["wrong"],
            )
        )
    write(f"facet_timer_{part}", output)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        summarize(job)
        live(job)
