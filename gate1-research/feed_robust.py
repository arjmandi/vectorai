"""Exact source resample distribution, deletion sensitivity and a sign check.

Costs concern the same fixed paths. No prespecified test or reserved source.
"""

import csv
import json
from itertools import product
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).parent
KEY = "restart_force"
FIELDS = ("field", "force", "restart_field", KEY)


def sign_check(delta):
    """Two-sided sign tail under independent equiprobable nonzero signs."""
    sample = [x for x in delta if x != 0]
    count = abs(sum(1 if x > 0 else -1 for x in sample))
    return sum(abs(sum(s)) >= count for s in product((-1, 1), repeat=len(sample))) / (
        2 ** len(sample)
    )


def quantile(ordered, p):
    x = p * (len(ordered) - 1)
    j = int(x)
    return ordered[j] + (x - j) * (ordered[min(j + 1, len(ordered) - 1)] - ordered[j])


def compare(rows, menu):
    group = sorted(set(x["i"] for x in rows))
    if len(group) != 5:
        raise ValueError("Expected five source groups")
    vals = {}
    for name in (KEY, *menu):
        v = [x for x in rows if x["method"] == name]
        keys = {(x["i"], x["version"]) for x in v}
        if (
            len(v) != 20
            or len(keys) != 20
            or keys
            != {(i, vname) for i in group for vname in ("original", "anchors", "markers", "both")}
        ):
            raise ValueError("Unpaired source")
        vals[name] = [fmean(x["bits"] for x in v if x["i"] == i) for i in group]

    def top(which):
        return min(menu, key=lambda name: fmean(vals[name][i] for i in which))

    def diff(g, i):
        return vals[g][i] - vals[KEY][i]

    n = len(group)
    chosen = top(range(n))
    fixed = [diff(chosen, i) for i in range(n)]
    deletion = []
    for i in range(n):
        train = [j for j in range(n) if i != j]
        g = top(train)
        deletion.append(
            dict(i=group[i], winner=g, train=fmean(diff(g, j) for j in train), test=diff(g, i))
        )
    delta = []
    for indices in product(range(n), repeat=n):
        g = top(indices)
        delta.append(fmean(diff(g, i) for i in indices))
    delta.sort()
    return dict(
        observed=chosen,
        mean=fmean(fixed),
        source=fixed,
        two_sided_if_fixed=sign_check(fixed),
        draws=len(delta),
        bootstrap=[quantile(delta, q) for q in (0.025, 0.975)],
        positive=sum(x > 0 for x in delta),
        deletions=deletion,
        crossfit=fmean(x["test"] for x in deletion),
    )


def main():
    first = json.loads((ROOT / "prior-lag.json").read_text())["rows"]
    second = json.loads((ROOT / "feed-ideal.json").read_text())["rows"]
    menu = list(dict.fromkeys(x["method"] for x in first if x["method"] not in FIELDS))
    earlier = {x["method"] for x in first}
    allrows = first + [x for x in second if x["method"] not in earlier]
    full = list(dict.fromkeys(x["method"] for x in allrows if x["method"] not in FIELDS))
    if (len(menu), len(full)) != (16, 25):
        raise ValueError("Method set changed")
    result = {"earlier": compare(first, menu), "expanded": compare(allrows, full)}
    for dest, key in (
        ("prior-lag-comparisons.csv", "earlier"),
        ("feed-ideal-comparisons.csv", "expanded"),
    ):
        with (ROOT / dest).open() as f:
            recorded = next(
                x
                for x in csv.DictReader(f)
                if x["method"] == KEY and x.get("metric", "bits") == "bits"
            )
        if (
            abs(float(recorded["gain"]) - result[key]["mean"]) > 1.0e-9
            or result[key]["observed"] != recorded["rival"]
        ):
            raise ValueError("Different point estimate")
    (ROOT / "feed-sensitivity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
