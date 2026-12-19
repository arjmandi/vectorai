"""Reproduce the paired contrasts from public numerical records alone."""

import csv
import io
import sys

import numpy as np

from src.data import RESULTS
from src.velocity_store import check_seals

from .hickory_fit import digest
from .hickory_grade import EMBED, GRADE, KEYS, METRICS
from .hickory_select import OLD_NAMES, PLANS
from .ladder_data import MAIN, NEW
from .ladder_views import LEVELS
from .subview_data import NAMES

CONTROLS = ("independent", "regression", "direct", "projection", "subview")
PANEL = {"main": (MAIN, 1044), "transfer": (NEW[-1:], 176), "remaining": (NAMES, 919)}
DRAWS = 10000


def data(semantic):
    with np.load(PLANS) as f:
        methods = f["methods"].tolist()
        values = f["paths"]
        labels = f["part"]
        names = f["id"]
    if len(set(names)) != 2139 or len(set(methods)) != len(methods) or methods[0] != "primary":
        raise ValueError("Check plans and identities")
    with np.load(GRADE) as f:
        if (
            f["methods"].tolist() != methods + list(KEYS)
            or f["plans"].item() != digest(PLANS)
            or not np.array_equal(f["part"], labels)
            or not np.array_equal(f["id"], names)
            or not np.array_equal(f["paths"][:, : len(methods)], values)
            or f["metrics"].tolist() != list(METRICS)
        ):
            raise ArithmeticError("Grades differ from plans")
        methods = f["methods"].tolist()
        x = f["values"]
        choices = f["paths"]
    if x.shape != (2139, len(methods), len(METRICS)) or not np.isfinite(x).all():
        raise ValueError("Invalid grades")
    if (
        np.any(x[:, :, :3] < 0.0)
        or np.any(x[:, :, :3] > 1.0)
        or np.any(x[:, :, 4:7] > [48, 112, 224])
        or np.any(x[:, :, 3:] < 0.0)
    ):
        raise ArithmeticError("Unexpected scores or prices")
    v = x[:, :, :3].mean(2)
    for j, key in enumerate(methods):
        if not key.endswith("_free") and np.any(x[:, j, 3] != 0):
            raise ArithmeticError("Lost earlier words")
        ceiling = methods.index("oracle_free" if key.endswith("_free") else "oracle")
        if np.any(v[:, j] > v[:, ceiling] + 1e-10):
            raise ArithmeticError("A forecast beat its own oracle")
    if semantic:
        with np.load(RESULTS / "hickory_cosine.npz") as f:
            if (
                f["grade"].item() != digest(GRADE)
                or f["methods"].tolist() != list(EMBED)
                or not np.array_equal(f["id"], names)
                or not np.array_equal(f["part"], labels)
                or f["values"].shape != (2139, len(EMBED), 3)
            ):
                raise ArithmeticError("Independent grades differ")
            order = [methods.index(k) for k in EMBED]
            x = x[:, order].copy()
            methods = list(EMBED)
            choices = choices[:, order]
            x[:, :, :3] = f["values"]
            if not np.isfinite(x).all() or np.any(np.abs(x[:, :, :3]) > 1.00001):
                raise ArithmeticError("Invalid cosine")
    return labels, methods, x, choices


def intervals(scores, seed, draws=DRAWS):
    """Reuse the paper counts across competitors and levels."""
    n, m, d = scores.shape
    if n == 0 or d != 3 or m < 2 or draws < 2:
        raise ValueError("Check panel")
    all_metrics = np.concatenate((scores.mean(2, keepdims=True), scores), axis=2)
    dx = all_metrics[:, 0:1] - all_metrics[:, 1:]
    rng = np.random.default_rng(seed)
    boot = np.empty((draws, m - 1, 4))
    for j in range(0, draws, 128):
        b = min(draws - j, 128)
        ids = rng.integers(n, size=(b, n)) + n * np.arange(b)[:, None]
        w = np.bincount(ids.ravel(), minlength=b * n).reshape(b, n) / n
        boot[j : j + b] = (w @ dx.reshape(n, -1)).reshape(b, m - 1, 4)
    return dx, np.quantile(boot, [0.005, 0.025, 0.975, 0.995], axis=0)


def panel_report(label, names, x, choices, semantic, seed, draws=DRAWS):
    scale = 1 if semantic else 100
    scores = scale * x[:, :, :3]
    dx, q = intervals(scores, seed, draws)
    needed = set(CONTROLS)
    means = []
    tests = []
    for i, k in enumerate(names):
        same = choices[:, 0] == choices[:, i]
        levels = scores[:, i].mean(0)
        means.append(
            dict(
                panel=label,
                method=k,
                n=len(x),
                macro=levels.mean(),
                **dict(zip(LEVELS, levels, strict=True)),
                same=int(same.all(1).sum()),
                same48=int(same[:, 0].sum()),
                same112=int(same[:, 1].sum()),
                same224=int(same[:, 2].sum()),
                lost=int(x[:, i, 3].sum()),
                lost_papers=int(np.count_nonzero(x[:, i, 3])),
                words48=x[:, i, 4].mean(),
                words112=x[:, i, 5].mean(),
                words224=x[:, i, 6].mean(),
                partial=x[:, i, 7].mean(),
                runs=x[:, i, 8].mean(),
                warnings=x[:, i, 9].mean(),
            )
        )
        if i == 0:
            continue
        required = not semantic and label == "main" and k in CONTROLS
        if required:
            needed.remove(k)
        delta = dx[:, i - 1].mean(0)
        improvement = bool(np.all(delta[1:] > 0))
        for j, metric in enumerate(("macro", *LEVELS)):
            pair = dx[:, i - 1, j]
            adj = required and j == 0
            lo, hi = (q[0, i - 1, j], q[3, i - 1, j]) if adj else (q[1, i - 1, j], q[2, i - 1, j])
            tests.append(
                dict(
                    panel=label,
                    method="primary",
                    compare=k,
                    metric=metric,
                    n=len(x),
                    difference=delta[j],
                    low=lo,
                    high=hi,
                    adjusted=int(adj),
                    wins=int(np.sum(pair > 1.0e-10)),
                    losses=int(np.sum(pair < -1.0e-10)),
                    positive_all_levels=int(improvement),
                    passed=int(lo > 0 and improvement) if adj else "",
                )
            )
    if not semantic and label == "main" and needed:
        raise ArithmeticError("Missing primary comparison")
    return means, tests


def save(name, rows, verify):
    file = RESULTS / f"hickory_{name}.csv"
    dest = io.StringIO(newline="")
    writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    raw = dest.getvalue().encode()
    if verify or file.exists():
        if file.read_bytes() != raw:
            raise ArithmeticError(f"Different table {name}")
    else:
        file.write_bytes(raw)


def run(semantic, verify):
    check_seals(
        "HICKORY-GRADES",
        "HICKORY-PLANS",
        "HICKORY-REPORT-CODE",
        "HICKORY-GRADE-CODE",
        "HICKORY-SELECTION",
        "HICKORY-FIT-PLAN",
    )
    if semantic:
        check_seals("HICKORY-COSINE")
    labels, methods, x, choices = data(semantic)
    if not set(OLD_NAMES).issubset(methods):
        raise ValueError("Earlier controls missing")
    results = []
    diffs = []
    for j, (label, (parts, size)) in enumerate(PANEL.items()):
        selected = np.isin(labels, parts)
        if int(selected.sum()) != size:
            raise ArithmeticError("Paper panel size changed")
        rows, pairs = panel_report(
            label, methods, x[selected], choices[selected], semantic, 823601 + j
        )
        results.extend(rows)
        diffs.extend(pairs)
        print(
            label,
            len(rows),
            rows[0]["macro"],
            sum(int(r["passed"] or 0) for r in pairs),
            flush=True,
        )
    tag = "semantic_" if semantic else ""
    save(tag + "summary", results, verify)
    save(tag + "difference", diffs, verify)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("Choose score or cosine and export or verify")
    run(
        {"score": False, "cosine": True}[sys.argv[1]],
        {"export": False, "verify": True}[sys.argv[2]],
    )
