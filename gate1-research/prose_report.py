"""Fixed 39-title cluster bootstrap, selecting the strongest aggregate per draw."""

import json

import numpy as np
from factor_lab import CAP, ROOT
from prose_data import HOME, SIZE, SOURCES, manifest

from common import save_csv, verify

STAGES = ("original", "edited", "pair")
COUNTS = (
    "n",
    "hit",
    "markers",
    "marker_hit",
    "marker_add",
    "marker_sub",
    "unsupported",
    "exact48",
    "exact112",
    "exact224",
)
PAIRS = ("pairs", "both", "sensitive", "collateral", "windows", "both_window")


def resample(groups):
    names, index = np.unique(groups, return_inverse=True)
    n = len(names)
    counts = np.random.default_rng(460919).multinomial(n, np.full(n, 1 / n), 10000)
    return np.vstack([np.ones(len(index)), counts[:, index]])


def compare(a, others, sign):
    stack = np.stack(list(others.values()))
    idx = np.argmax(sign * stack, axis=0)
    best = stack[idx, np.arange(len(idx))]
    delta = sign * (a - best)
    lo, hi, alo, ahi = np.quantile(delta[1:], [0.025, 0.975, 0.005, 0.995])
    return dict(
        rival=list(others)[idx[0]],
        winner_draws=int((idx[1:] == idx[0]).sum()),
        score=a[0],
        best=best[0],
        gain=delta[0],
        lo=lo,
        hi=hi,
        adjusted_lo=alo,
        adjusted_hi=ahi,
        passed=int(alo > 0),
    )


def summarize():
    manifest()
    rows = [json.loads((HOME / f"{i:02}.json").read_text()) for i in SOURCES]
    groups = [r["group"] for r in rows]
    assert len(set(groups)) == 39 and len(rows) == 40
    weights = resample(groups)
    summary = []
    comparisons = []
    pair_summary = []
    costs = []
    for stage in STAGES:
        metrics = {}
        for m in rows[0]["rows"]:
            values = [r["rows"][m][stage] for r in rows]

            def count(key, values=values):
                return weights @ np.array([v[key] for v in values])

            if stage == "pair":
                assert [v["pairs"] for v in values] == [r["edits"] for r in rows]
                tally = {k: int(count(k)[0]) for k in PAIRS}
                metrics[m] = dict(both=100 * count("both") / count("pairs"))
                pair_summary.append(dict(method=m, **tally, pct=metrics[m]["both"][0]))
                continue
            assert all(v["n"] == SIZE for v in values)
            if m != "teacher":
                for i, v in zip(SOURCES, values, strict=True):
                    path = ROOT / "tmp" / "prose" / f"{i:02}-{stage}-{m}.bin"
                    wire = verify(path, v["wire_sha"]).read_bytes()
                    assert len(wire) == v["cap"] == CAP and not any(wire[v["used"] :])
                timing = dict(
                    method=m,
                    version=stage,
                    cap=CAP,
                    prior=values[0]["prior_bytes"],
                    encode_s=np.mean([r["encoder_s"][STAGES.index(stage)] for r in rows]),
                )
                for k in (
                    "fit_s",
                    "wall_s",
                    "read_s",
                    "solve_s",
                    "writer_peak",
                    "reader_peak",
                    "used",
                ):
                    timing[k] = (
                        (max if "peak" in k else np.mean)([v[k] for v in values])
                        if k in values[0]
                        else ""
                    )
                costs.append(timing)
            tally = {k: int(count(k)[0]) for k in COUNTS}
            metrics[m] = dict(
                rrse=100 * np.sqrt(count("sse") / count("energy")),
                top1=100 * count("hit") / count("n"),
            )
            summary.append(
                dict(
                    method=m,
                    version=stage,
                    **tally,
                    spans_per_level=len(values) * 4,
                    **{k: v[0] for k, v in metrics[m].items()},
                )
            )
        direct = [k for k in metrics if k != "teacher" and not k.endswith("_ode")]
        assert len(direct) == 11
        for metric, a in metrics["1_ode"].items():
            for kind, rivals in [
                ("primary", direct),
                ("matched", [k for k in direct if k.startswith("1_")]),
                ("initial", ["1_identity"]),
                ("prefix", ["prefix_full"]),
            ]:
                result = compare(
                    a, {k: metrics[k][metric] for k in rivals}, -1 if metric == "rrse" else 1
                )
                comparisons.append(
                    dict(version=stage, metric=metric, group=kind, candidate="1_ode", **result)
                )
                if kind == "primary":
                    print(stage, metric, result)
    assert sum(x["group"] == "primary" for x in comparisons) == 5
    for name, data in [
        ("summary", summary),
        ("pairs", pair_summary),
        ("comparisons", comparisons),
        ("costs", costs),
    ]:
        save_csv(ROOT / f"prose-{name}.csv", data)
    return summary, pair_summary, comparisons


if __name__ == "__main__":
    summarize()
