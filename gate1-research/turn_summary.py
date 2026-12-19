"""Paired, exploratory development comparisons at the discrete stage."""

import json

import numpy as np
from drop_pilot import capacity
from qa_report import draws
from surface_fit import ROOT

from common import save_csv


def read(name):
    return json.loads((ROOT / name).read_text())


def group(rows):
    return {method: [r["methods"][method]["right"] for r in rows] for method in rows[0]["methods"]}


def contrast(runs, sites, w, stage, b):
    pool = {}
    for title, d in runs:
        assert all(r["uid"] == y["uid"] for r, y in zip(d["rows"], sites, strict=True))
        for mode, nums in group(d["rows"]).items():
            pool[f"{mode}-{title}"] = w @ np.array(nums)
    f = {k: v for k, v in pool.items() if k.startswith("field-")}
    rivals = {k: v for k, v in pool.items() if not k.startswith(("field-", "euler-"))}

    def best(c):
        return max(c, key=lambda k: c[k][0]), np.max(list(c.values()), axis=0)

    field, left = best(f)
    direct, right = best(rivals)
    row0, row = best({k: v for k, v in rivals.items() if k.startswith("row-")})
    _, full = best({k: v for k, v in pool.items() if not k.startswith("field-")})
    n = w @ np.array([r["n"] for r in sites])
    size = sum(capacity(r["n"], b) for r in sites)
    out = []
    for versus, y, label in (
        (direct, right, "direct"),
        (row0, row, "row"),
        ("incl. 48 steps", full, "all"),
    ):
        diff = (left - y) * 100 / n
        lo, hi, L, U = np.quantile(diff[1:], [0.025, 0.975, 0.025 / 24, 1 - 0.025 / 24])
        r = dict(
            stage=stage,
            b=b,
            bytes=size,
            n=int(n[0]),
            field=field,
            correct=int(left[0]),
            subset=label,
            best=versus,
            rival=int(y[0]),
            gain=diff[0],
            lo=lo,
            hi=hi,
            sim_lo=L,
            sim_hi=U,
        )
        out.append(r)
    return out


def main():
    sites = read("drop-split.json")["dev"]["rows"]
    w = draws([d["group"] for d in sites], 249500)
    summaries = []
    table = []
    for stage, items in (
        ("subset", read("repeat-pilot.json")),
        ("rotated", read("turn-pilot.json")),
        ("adaptive", read("turn-range.json")["entries"]),
    ):
        for b in sorted(set(r["rate"] for r in items)):
            cases = [r for r in items if r["rate"] == b]
            runs = []
            for r in cases:
                title = (
                    f"K{r['keep']}"
                    if "keep" in r
                    else f"L{r['level']}G{r['gain']}S{int(r.get('slope', 6 if b == 16 else 12))}"
                )
                config = r["run"]
                runs.append((title, config))
                for method, score in config["totals"].items():
                    table.append(
                        dict(
                            stage=stage,
                            cap=b,
                            design=title,
                            alpha=config["alpha"],
                            method=method,
                            **score,
                        )
                    )
            summaries.extend(contrast(runs, sites, w, stage, b))
    assert len(summaries) == 24
    save_csv(ROOT / "turn-development.csv", summaries)
    save_csv(ROOT / "turn-settings.csv", table)


if __name__ == "__main__":
    main()
