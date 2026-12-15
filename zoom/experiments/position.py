"""Position of a generated note, all word costs fixed. No source material exported."""

import json
import sys

import pandas as pd

from src.data import OUT
from src.position import candidates, ceiling, text

from .accounts_metrics import rouge
from .common import bootstrap, write
from .headline import CHOICE, compare, panel

SELECT = OUT / "position.json"


def run(part):
    config = json.loads(CHOICE.read_text())["pinned"]
    records = []
    for h, z, ref, bart, _raw, _seconds in panel(part):
        a, b, _, _ = compare(h, config, z)
        options = candidates(h, a, bart)
        at, ideal = ceiling(h, a, ref[1])
        scores = {k: at[cut] for k, cut in options.items()}
        scores.update(ideal)
        scores["released"] = rouge(text(bart), text(ref[1]))
        scores["history"] = rouge(text(h.render(b, False)), text(ref[1]))
        records.append(dict(both=bool(ref[0]), **scores))
    name = "position_" + part
    data = pd.DataFrame(records)
    if part == "dev":
        pool = [k for k in options if k != "proxy"]
        SELECT.write_text(json.dumps({"position": data[pool].mean().idxmax()}, indent=2) + "\n")
    best = json.loads(SELECT.read_text())["position"]
    rows = []
    diff = []
    for group, d in (("all", data), ("paired", data[data.both]), ("short_only", data[~data.both])):
        for arm in data.columns[1:]:
            points = d[arm].to_numpy()
            baseline = d.released.to_numpy()
            rows.append(
                dict(
                    group=group,
                    method=arm,
                    picked=int(arm == best),
                    n=len(d),
                    score=points.mean(),
                    lower=int((points < baseline).sum()),
                    higher=int((points > baseline).sum()),
                    helping=int((points > d["first"].to_numpy() + 1e-12).sum()),
                )
            )
            for control in ("first", "released", "history"):
                delta, lo, hi = bootstrap(
                    points - d[control].to_numpy(), d.index.to_numpy(), n=5000
                )
                diff.append(
                    dict(
                        group=group,
                        method=arm,
                        control=control,
                        n=len(d),
                        delta=delta,
                        lo=lo,
                        hi=hi,
                    )
                )
    write(name, rows)
    write(name + "_diff", diff)
    print(part, best, data.mean().to_dict(), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)
