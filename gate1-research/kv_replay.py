"""Recheck published packet scores. Add asymmetric control on coarsened keys."""

import json
import resource

import numpy as np
from factor_lab import ROOT, clock
from kv_code import KINDS, encode
from kv_targets import WORK

from common import BOOKS, save_csv, save_json, verify
from evaluate import NOVEL_RIVALS, SCORES, grouped_ssq, paired_ssq, restore_case, wire_for
from grade import SEED, get, weights
from novels import evaluation, original
from record import Payload
from separate import run
from static import kmeans

CAP = 32768


def fit(k, v, kind):
    n = 96
    borders = np.arange(n + 1) * len(k) // n
    if kind == "midpoint":
        idx = (borders[1:] + borders[:-1]) // 2
        a, b = [t[idx].transpose(1, 0, 2).astype(float) for t in (k, v)]
        count = None
    else:
        a = np.zeros((12, n, 32))
        b = np.zeros_like(a)
        count = np.zeros((12, n), int)
        for h in range(12):
            x = k[:, h].astype(float)
            z = v[:, h].astype(float)
            if kind == "bins":
                count[h] = np.diff(borders)
                a[h] = np.add.reduceat(x, borders[:-1], axis=0) / count[h, :, None]
                b[h] = np.add.reduceat(z, borders[:-1], axis=0) / count[h, :, None]
            else:
                centers, _, ids = kmeans(x, n, 9003 + h, iterations=12, sample=8192)
                count[h] = np.bincount(ids, minlength=n)
                if not count[h].min():
                    raise ValueError("Empty group")
                for target, src in [(a, x), (b, z)]:
                    target[h] = (
                        np.stack([np.bincount(ids, weights=c, minlength=n) for c in src.T], axis=1)
                        / count[h, :, None]
                    )
    return encode(a, b, count, kind, CAP)


def main():
    q, starts, strata = evaluation()
    assert len(strata) == 406 and len(q) == 10912
    meta = json.loads((ROOT / "kv-targets.json").read_text())
    y = [np.load(verify(WORK / f"{b}.npy", meta[str(b)]["hash"]), mmap_mode="r") for b in BOOKS]
    info = get(SCORES / f"novel-{CAP}-target.npz")
    np.testing.assert_allclose(paired_ssq(y, starts), info["differences"], rtol=1e-11)
    w = weights(strata, SEED)
    methods = ("flow", *NOVEL_RIVALS, *KINDS)
    scores = {}
    rows = []
    for method in methods:
        diffs = []
        for i, b in enumerate(BOOKS):
            tick = clock()
            if method in KINDS:
                source = original(b)
                begin = clock()
                wire = fit(*source, method)
                file = WORK / f"{b}-{method}.bin"
                file.write_bytes(wire)
                fit_s = clock() - begin
                mid = clock()
                z, p, files = run(file.read_bytes(), ROOT / "kv_code.py", q=q)
                used = 32 + 96 * 12 * (24 if method == "midpoint" else 28)
            else:
                wire = wire_for(f"novel-{b}", CAP, method)
                used = Payload(wire).used
                mid = clock()
                fit_s = ""
                z, p, files = restore_case(f"novel-{b}", CAP, method, q=q)
            sec = clock() - mid
            assert len(wire) == CAP and not p and z.shape == y[i].shape and not any(wire[used:])
            diff = z - y[i]
            diffs.append(diff)
            rows.append(
                dict(
                    method=method,
                    book=b,
                    cap=CAP,
                    used=used,
                    fit_s=fit_s,
                    wall_read_s=sec,
                    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    rrse=100 * np.linalg.norm(diff) / np.linalg.norm(y[i]),
                    inputs=" ".join(files),
                )
            )
            print(method, b, round(clock() - tick, 2), flush=True)
        error = np.stack([grouped_ssq(z, starts) for z in diffs])
        delta = paired_ssq(diffs, starts)
        if method not in KINDS:
            old = get(SCORES / f"novel-{CAP}-{method}.npz")
            np.testing.assert_allclose(error, old["error"], rtol=5e-9, atol=1e-8)
            np.testing.assert_allclose(delta, old["differences"], rtol=5e-9, atol=1e-8)
        save_json(
            ROOT / "kv-groups" / (method + ".json"),
            dict(error=error.tolist(), differences=delta.tolist()),
        )
        scores[method] = {}
        for key in ("energy", "centered", "differences"):
            num, den = (
                (delta, info[key]) if key == "differences" else (error.sum(0), info[key].sum(0))
            )
            scores[method][key] = 100 * np.sqrt((w @ num) / (w @ den))
        save_csv(ROOT / "kv-times.csv", rows)
    summary = []
    for key in scores["flow"]:
        stack = np.stack([scores[m][key] for m in methods[1:]])
        idx = stack.argmin(0)
        best = stack[idx, np.arange(len(idx))]
        for method in methods:
            s = scores[method][key]
            delta = best - s
            lo, hi, adjlo, adjhi = np.quantile(delta[1:], [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
            summary.append(
                dict(
                    metric=key,
                    method=method,
                    relative=s[0],
                    rival=methods[1 + idx[0]],
                    best=best[0],
                    gain=delta[0],
                    lo=lo,
                    hi=hi,
                    adjusted_lo=adjlo,
                    adjusted_hi=adjhi,
                )
            )
    save_csv(ROOT / "kv-scores.csv", summary)


if __name__ == "__main__":
    main()
