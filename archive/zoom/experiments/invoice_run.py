"""Numerical witnesses for question-level reader selection, scored on the existing logs."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

from src.data import OUT, RESULTS, squad
from src.invoice import Experiment, proof
from src.invoice_exact import rational
from src.menu_bound import SCALE

from .common import write
from .recovery_panels import read, workload


def extract(key, source, methods):
    ids = workload(source)[:10000]
    with np.load(RESULTS / f"recovery_live_{key}.npz", allow_pickle=False) as archive:
        ids8, order = archive["proposals"].transpose(1, 0, 2)
        assert np.all(np.sort(order, 1) == np.arange(8))
        right = ids8 == source.labels[ids, None]
        late = right[:, 3:].any(1)
        hard = np.take_along_axis(right, order, 1)[:, 3:].any(1)
        full = archive["fixed8"]
        cols = []
        for method in methods:
            a = archive[method]
            assert np.array_equal(a[:, 0], ids)
            assert np.array_equal(a[:, 6], a[:, 1] == source.labels[ids])
            assert np.array_equal(a[:, 8:10], a[:, 8:10].astype(int))
            same = a[:, 1] == full[:, 1]
            copy = same & (a[:, 2:4] == full[:, 2:4]).all(1)
            cols.append(
                list(
                    zip(
                        a[:, 9].astype(int).tolist(),
                        a[:, 8].astype(int).tolist(),
                        a[:, 5].tolist(),
                        a[:, 6].astype(int).tolist(),
                        (copy.astype(int) + same).tolist(),
                        strict=True,
                    )
                )
            )
    return list(
        zip(
            order[:, :3].tolist(),
            late.astype(int).tolist(),
            hard.astype(int).tolist(),
            zip(*cols, strict=True),
            strict=True,
        )
    )


def cases(smoke):
    methods = list(json.loads((OUT / "recovery-live.json").read_bytes())["methods"])
    assert methods[0] == "fixed8"
    runs = {"original": [extract("test", squad("test"), methods)]}
    if not smoke:
        runs["additional"] = [extract(key, source, methods) for key, source in read()]
    result = {}
    stats, direct, curve = [], [], []
    for name, panels in runs.items():
        trial = Experiment(panels, len(methods))
        point = trial.pointwise()
        for bill, charges in point.items():
            for kind, v in charges.items():
                stem = dict(sample=name, n=trial.n, bill=bill)
                if kind == "curve":
                    for level, w in v.items():
                        curve.append(
                            dict(
                                **stem,
                                level=level,
                                total=w["bill"],
                                required=w["required"],
                                positive=w["positive"],
                                last=w["last"],
                                mean=w["bill"] / trial.n,
                            )
                        )
                else:
                    direct.append(dict(**stem, kind=kind, **v, mean=v["total"] / trial.n))
        print("ready", name, trial.n, trial.late, trial.hard, flush=True)
        log = {}
        for label, task in trial.jobs():
            cert, choices, prices, pivots = rational(task)
            bill, scope, floor = label.split("/")
            low = float(cert.low / (SCALE * trial.n))
            high = float(cert.high / (SCALE * trial.n))
            print(
                name, label, len(task.blocks), "%.7f" % low, "%.7f" % high, cert.exact, flush=True
            )
            row = dict(
                sample=name,
                n=trial.n,
                bill=bill,
                scope=scope,
                floor=floor,
                groups=trial.n if scope == "question" else len(task.blocks),
                blocks=len(task.blocks),
                low=low,
                high=high,
                exact=cert.exact,
                pivots=pivots,
            )
            for j, k in enumerate(("f1", "hit", "late", "hard")):
                row[k] = (
                    float(cert.losses[j] / (SCALE * (trial.n, trial.n, trial.late, trial.hard)[j]))
                    if j < len(prices)
                    else ""
                )
            stats.append(row)
            log[label] = proof(cert, choices, prices)
        result[name] = dict(panels=panels, certs=log, point=point)
    if smoke:
        return
    write("invoice_limits", stats)
    write("invoice_exact", direct)
    write("invoice_curve", curve)
    data = json.dumps(dict(names=methods, sets=result), separators=(",", ":"), allow_nan=False)
    path = Path(OUT) / "individual-readers.json.gz"
    path.write_bytes(gzip.compress(data.encode(), compresslevel=6, mtime=0))


if __name__ == "__main__":
    if sys.argv[1:] not in (["smoke"], ["all"]):
        raise SystemExit("use smoke or all")
    cases(sys.argv[1] == "smoke")
