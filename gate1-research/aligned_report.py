"""Source-group resampling within each corpus, all alternatives reselected per draw."""

import json

import numpy as np
from aligned_data import PAIRS, SOURCES, N
from aligned_score import PACKETS, RESULT, TYPES, fingerprint
from factor_lab import CAP, ROOT
from prose_data import SIZE
from prose_report import COUNTS
from prose_report import PAIRS as PAIR_FIELDS

from common import save_csv, verify


def resample():
    rng = np.random.default_rng(309416)
    samples = np.hstack([rng.multinomial(N, np.full(N, 1 / N), 10000) for _ in SOURCES])
    return np.vstack([np.ones(samples.shape[1]), samples])


def contrast(a, others, sign, primary):
    stack = np.stack(list(others.values()))
    valid = np.isfinite(a) & np.isfinite(stack).all(axis=0)
    assert valid[0]
    idx = (stack[:, valid] * sign).argmax(axis=0)
    y = stack[:, valid][idx, np.arange(len(idx))]
    gain = sign * (a[valid] - y)
    lo, hi, low, high = np.quantile(gain[1:], [0.025, 0.975, 0.025 / 7, 1 - 0.025 / 7])
    return dict(
        rival=list(others)[idx[0]],
        winner_draws=int((idx[1:] == idx[0]).sum()),
        excluded_draws=int((~valid).sum()),
        score=a[0],
        best=y[0],
        gain=gain[0],
        lo=lo,
        hi=hi,
        adjusted_lo=low if primary else "",
        adjusted_hi=high if primary else "",
        pass_test=int(low > 0) if primary else "",
    )


def ratio(n, d):
    return np.divide(100 * n, d, out=np.full_like(d, np.nan, dtype=float), where=(d > 0))


def summarize():
    groups = fingerprint()
    rows = [json.loads((RESULT / f"{tag}.json").read_text()) for tag in groups]
    assert len(rows) == len(SOURCES) * N and all(
        r["tag"] == k for r, k in zip(rows, groups, strict=True)
    )
    weights = resample()
    summary = []
    pairs = []
    comparisons = []
    costs = []
    for stage in ("original", "edited", "pair"):
        scores = {}
        for m in rows[0]["rows"]:
            values = [r["rows"][m][stage] for r in rows]

            def count(key, values=values):
                return weights @ np.array([v[key] for v in values])

            if stage == "pair":
                tally = {k: int(count(k)[0]) for k in (*PAIR_FIELDS, "same", "same_correct")}
                assert tally["same"] + tally["pairs"] == len(rows) * SIZE
                scores[m] = {}
                for key, terms in zip(TYPES, PAIRS, strict=True):
                    cols = {
                        k: weights @ np.array([v[key][k] for v in values])
                        for k in ("both", "pairs", "sensitive", *terms)
                    }
                    scores[m][key] = ratio(cols["both"], cols["pairs"])
                    for k, v in cols.items():
                        tally[key + "_" + k] = int(v[0])
                assert sum(tally[key + "_both"] for key in TYPES) == tally["both"]
                pairs.append(dict(method=m, **tally))
                continue
            assert all(v["n"] == SIZE for v in values)
            if not m.startswith("teacher"):
                for r, v in zip(rows, values, strict=True):
                    path = PACKETS / f"{r['tag']}-{stage}-{m}.bin"
                    wire = verify(path, v["wire_sha"]).read_bytes()
                    assert len(wire) == v["cap"] == CAP and not any(wire[v["used"] :])
                timing = dict(
                    method=m,
                    version=stage,
                    cap=CAP,
                    prior=values[0]["prior_bytes"],
                    encode_s=np.mean([r["encoder_s"][int(stage == "edited")] for r in rows]),
                )
                for k in (
                    "fit_s",
                    "wall_s",
                    "read_s",
                    "solve_s",
                    "writer_peak",
                    "reader_peak",
                    "used",
                    "changes",
                    "improvement",
                    "reference",
                    "different",
                ):
                    col = [v[k] for v in values if k in v]
                    func = (
                        max
                        if k in ("reference", "writer_peak", "reader_peak")
                        else sum
                        if k == "different"
                        else np.mean
                    )
                    timing[k] = func(col) if col else ""
                costs.append(timing)
            tally = {k: int(count(k)[0]) for k in COUNTS}
            scores[m] = dict(
                rrse=100 * np.sqrt(count("sse") / count("energy")),
                top1=ratio(count("hit"), count("n")),
            )
            summary.append(
                dict(
                    method=m,
                    version=stage,
                    **tally,
                    spans_per_level=len(values) * 4,
                    **{k: v[0] for k, v in scores[m].items()},
                )
            )
        direct = [k for k in scores if not k.startswith("teacher") and not k.endswith("_ode")]
        assert len(direct) == 20
        for metric in scores["inverse_ode"]:
            for kind, candidate, rivals in [
                ("primary", "inverse_ode", direct),
                ("same_footprint", "inverse_ode", [k for k in direct if not k.endswith("_stack")]),
                ("same_writer", "base_ode", [k for k in direct if k.startswith("base_")]),
                ("initial", "inverse_ode", ["base_identity"]),
                ("inverse_fit", "inverse_ode", ["base_ode"]),
                ("metric_change", "base_ode", ["1_ode"]),
                ("metric_only", "base_identity", ["1_identity"]),
                (
                    "old_direct",
                    "inverse_ode",
                    [k for k in direct if k.startswith(("0_", "1_", "prefix"))],
                ),
                ("direct_inverse_fit", "inverse_stack", ["base_stack"]),
                ("teacher64", "inverse_ode", ["teacher"]),
                ("teacher384", "inverse_ode", ["teacher384"]),
            ]:
                result = contrast(
                    scores[candidate][metric],
                    {m: scores[m][metric] for m in rivals},
                    -1 if metric == "rrse" else 1,
                    kind == "primary",
                )
                comparisons.append(
                    dict(version=stage, metric=metric, group=kind, candidate=candidate, **result)
                )
                if kind == "primary":
                    print(
                        stage,
                        metric,
                        result["rival"],
                        *[
                            round(float(result[k]), 4)
                            for k in ("score", "best", "gain", "lo", "hi")
                        ],
                    )
    assert sum(x["group"] == "primary" for x in comparisons) == 7
    for name, data in [
        ("summary", summary),
        ("pairs", pairs),
        ("comparisons", comparisons),
        ("costs", costs),
    ]:
        save_csv(ROOT / f"aligned-{name}.csv", data)
    return summary, pairs, comparisons


if __name__ == "__main__":
    summarize()
