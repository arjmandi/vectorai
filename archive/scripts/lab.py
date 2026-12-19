"""Bundle measured traces into a portable offline reader."""

import csv
import json
from statistics import median

import numpy as np

from vectorai import decode

from .benchmark import DATA, RESULTS, ROOT


def table(name):
    with (RESULTS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def bundle():
    records = {}
    for row in table("rates"):
        key = "-".join(row[k] for k in ("year", "station", "product"))
        if key in records:
            continue
        x = np.fromfile(DATA / f"{key}.i16", dtype="<i2")
        buf = (RESULTS / "archives" / f"{key}.vai").read_bytes()
        base = decode(buf, 65534).samples
        start = max(0, min(len(x) - 169, int(np.argmax(abs(base.astype(int) - x))) - 84))
        data = dict(
            station=row["name"],
            year=int(row["year"]),
            p=row["product"],
            hours=len(x),
            start=start,
            archive=len(buf),
            x=x[start : start + 169].tolist(),
            reads=[],
        )
        for e in (65534, 10, 1, 0):
            y = decode(buf, e)
            r = next(
                (
                    d
                    for d in table("rates")
                    if key == "-".join(d[k] for k in ("year", "station", "product"))
                    and int(d["tolerance"]) == e
                ),
                None,
            )
            data["reads"].append(
                dict(
                    used=y.consumed,
                    bound=y.bound,
                    worst=int(max(abs(x.astype(int) - y.samples))),
                    baseline=int(r["best_bytes"]) if r else None,
                    y=y.samples[start : start + 169].tolist(),
                )
            )
        records[key] = data
    lengths = table("lengths")
    series = {}
    for r in lengths:
        sid = r["station"] + "-" + r["product"]
        series.setdefault(sid, []).append([int(r["n"]), int(r["saved"])])
    noise = table("noise")
    series["noise"] = [
        [s, int(median(int(r["saved"]) for r in noise if int(r["sigma"]) == s))]
        for s in sorted({int(r["sigma"]) for r in noise})
    ]
    html = (ROOT / "report/lab.html").read_text()
    dest = ROOT / "output/Vectorai.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(html.replace("/*DATA*/", json.dumps([records, series], separators=(",", ":"))))


if __name__ == "__main__":
    bundle()
