"""Post-fit static response evaluation against the original and additional controls."""

import json
import resource

import numpy as np
from factor_lab import ROOT, clock
from kv_code import KINDS as OLDER
from kv_targets import WORK
from matching_code import CAP, SLOTS, solve
from matching_fit import HOME, KINDS, TRACE

from common import BOOKS, save_csv, save_json, verify
from evaluate import NOVEL_RIVALS, SCORES, grouped_ssq, paired_ssq
from grade import SEED, get, weights
from novels import evaluation
from separate import run


def lower_bound(y, slots):
    # Every attention output with t values lies in their affine hull.
    z = y - y.mean(0)
    spectrum = np.stack([np.linalg.eigvalsh(z[:, h].T @ z[:, h]) for h in range(12)])
    residual = np.maximum(spectrum[:, : max(0, 32 - (slots - 1))], 0).sum()
    return dict(
        slots=slots,
        lower_sse=float(residual),
        energy=float((y**2).sum()),
        centered=float((z**2).sum()),
        lower_rrse=100 * np.sqrt(residual / (y**2).sum()),
        lower_centered=100 * np.sqrt(residual / (z**2).sum()),
    )


def main():
    report = {b: json.loads((TRACE / f"{b}.json").read_text()) for b in BOOKS}
    q, starts, strata = evaluation()
    meta = json.loads((ROOT / "kv-targets.json").read_text())
    target = [
        np.load(verify(WORK / f"{b}.npy", meta[str(b)]["hash"]), mmap_mode="r") for b in BOOKS
    ]
    info = get(SCORES / f"novel-{CAP}-target.npz")
    np.testing.assert_allclose(paired_ssq(target, starts), info["differences"], rtol=1e-11)
    floors = [
        dict(book=b, **lower_bound(y, t))
        for b, y in zip(BOOKS, target, strict=True)
        for t in (1, 20, 38)
    ]
    save_csv(ROOT / "matching-bounds.csv", floors)
    costs = []
    fresh = [f"{k}{p}" for k in KINDS for p in SLOTS]
    for method in fresh:
        diffs = []
        for i, b in enumerate(BOOKS):
            entry = report[b]["assets"][method]
            file = verify(HOME / f"{b}-{method}.bin", entry["sha256"])
            data = file.read_bytes()
            assert (
                len(data)
                == CAP
                == sum(entry[k] for k in ("header", "kv", "bias", "scales", "padding"))
            )
            t = clock()
            z, no_answers, inputs = run(data, ROOT / "matching_code.py", q=q)
            wall = clock() - t
            assert not no_answers
            np.testing.assert_allclose(z[:25], solve(data, q[:25]), rtol=1e-10, atol=1e-11)
            diff = z - target[i]
            diffs.append(diff)
            logs = [r for r in report[b]["log"] if r["method"] == method]
            assert len(logs) == 12
            costs.append(
                dict(
                    book=b,
                    method=method,
                    **entry,
                    reference_s=sum(r["compute_reference_s"] for r in logs),
                    selection_s=sum(r["search_s"] for r in logs),
                    fit_s=sum(r["fit_s"] for r in logs),
                    calibration_error=np.mean([r["stored"] for r in logs]),
                    unquantized_values=np.mean([r["continuous"] for r in logs]),
                    wall_read_s=wall,
                    writer_peak=report[b]["peak"],
                    reader_peak_upper=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                    rrse=100 * np.linalg.norm(diff) / np.linalg.norm(target[i]),
                    files=" ".join(inputs),
                )
            )
        err = np.stack([grouped_ssq(d, starts) for d in diffs])
        between = paired_ssq(diffs, starts)
        save_json(
            TRACE / (method + ".json"), dict(error=err.tolist(), differences=between.tolist())
        )
        print(method, round(100 * np.sqrt(err.sum() / info["energy"].sum()), 4), flush=True)
    save_csv(ROOT / "matching-times.csv", costs)
    methods = ["flow", *NOVEL_RIVALS, *OLDER, *fresh]
    w = weights(strata, SEED)
    summary = []
    for metric in ("energy", "centered", "differences"):
        scores = {}
        for m in methods:
            directory = TRACE if m in fresh else ROOT / "kv-groups"
            row = json.loads((directory / f"{m}.json").read_text())
            num, den = (
                (np.array(row["differences"]), info[metric])
                if metric == "differences"
                else (np.array(row["error"]).sum(0), info[metric].sum(0))
            )
            scores[m] = 100 * np.sqrt((w @ num) / (w @ den))
        for group, rivals in [("all", methods[1:]), ("matching", fresh)]:
            stack = np.stack([scores[m] for m in rivals])
            idx = stack.argmin(0)
            best = stack[idx, np.arange(len(idx))]
            for m in methods:
                delta = best - scores[m]
                lo, hi, a, b = np.quantile(delta[1:], [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
                summary.append(
                    dict(
                        group=group,
                        method=m,
                        metric=metric,
                        rrse=scores[m][0],
                        rival=rivals[idx[0]],
                        best=best[0],
                        gain=delta[0],
                        lo=lo,
                        hi=hi,
                        adjusted_lo=a,
                        adjusted_hi=b,
                    )
                )
    save_csv(ROOT / "matching-scores.csv", summary)


if __name__ == "__main__":
    main()
