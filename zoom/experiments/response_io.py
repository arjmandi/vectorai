"""Publish comparable receipts while keeping the original projections private."""

import csv
import io

import numpy as np

from src.data import RESULTS
from src.response_audit import HOME, check, stamp, table_set


def rows(k):
    with (RESULTS / f"{k}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(tag, data, mode):
    check(mode in ("export", "verify", "replay") and data)
    check(all(list(r) == list(data[0]) for r in data))
    path = RESULTS / f"response_{tag}.csv"
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    if mode == "export" and not path.exists():
        with path.open("xb") as f:
            f.write(buf.getvalue().encode())
    if mode == "replay":
        saved = rows("response_" + tag)
        for a, b in zip(saved, csv.DictReader(io.StringIO(buf.getvalue())), strict=True):
            check(list(a) == list(b))
            for key in a:
                if a[key] != b[key]:
                    if a[key].lstrip("-").isdigit() and b[key].lstrip("-").isdigit():
                        check(False, key)
                    check(
                        np.isclose(float(a[key]), float(b[key]), atol=5.0e-9, rtol=3.0e-9),
                        key,
                        a[key],
                        b[key],
                    )
    else:
        check(path.read_bytes() == buf.getvalue().encode(), path)


def save(path, data, mode):
    if mode == "export" and not path.exists():
        tmp = path.with_suffix(".pending")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **data)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as z:
        check(set(z.files) == set(data))
        for k, v in data.items():
            check(np.array_equal(z[k], v), path, k)


def tables():
    with np.load(HOME / "solver.npz", allow_pickle=False) as z:
        a = dict(z)
    table_set(a)
    report = rows("response_tables")
    check(set(a) == {r["table"] for r in report} and len(a) == len(report))
    for r in report:
        k = r["table"]
        check(stamp({k: a[k]}) == r["sha"])
    return a
