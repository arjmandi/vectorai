"""Replay complete outcomes of a finite menu of widths and verification decisions."""

import json
import sys
import time

import numpy as np

from src.data import OUT
from src.quality_cost import envelope, observed
from src.selective import ACTIONS, proposed, take, vectorized

from .aperture_eval import HOME
from .common import write
from .crop_eval import Crops

CACHE = HOME / "actions"
WIDTHS = ("w64", "w96", "w128", "short", "careful", "full")
BASE = [("pointer", "preview")] + [(k, action) for k in WIDTHS for action in ACTIONS[1:]]
MENU = [*BASE, ("reference", "fixed8")]
METRICS = ("em", "f1", "hit", "grounded", "reads", "tokens", "charge")
SETTINGS = json.loads((OUT / "bounded.json").read_bytes())


def charges(count, paid):
    return paid + 20 * count + 16 * (count > 0)


def path(split):
    return CACHE / (split + ".npz")


def record(split):
    CACHE.mkdir(parents=True, exist_ok=True)
    data = Crops(split, "main")
    t = data.t
    row = t.i
    summary = []
    current = []
    with np.load(HOME / f"{split}_main_anchors.npz") as f:
        assert np.array_equal(f["ids"][t.rows], t.ids)
        x = f["raw"][t.rows]
    with np.load(HOME / f"{split}_dflow_anchors.npz") as f:
        assert np.array_equal(f["ids"][t.rows], t.ids)
        x2 = f["raw"][t.rows]
    with np.load(HOME / f"{split}_query.npz") as f:
        qsize = np.diff(f["ptr"])[t.rows]
    with np.load(HOME / f"{split}_doc.npz") as f:
        dsize = np.diff(f["ptr"])[t.ids]
    assert np.allclose(data.raw, x[:, :, 2], atol=0.01)
    order, b = proposed(t.p, x, 2.0)
    current.append(np.column_stack([data.direct[:, :6], np.zeros(len(row))]))
    label = t.hit.argmax(1)
    late = t.hit.any(1) & (label >= 3)
    origin = np.arange(len(row))[:, None]
    for width in WIDTHS:
        data.change(width)
        outputs = take(t.o, order)
        loc, depth = vectorized(b, outputs[:, :, 2:4], SETTINGS)
        for i in range(1, len(ACTIONS)):
            visits = depth[:, i]
            win = order[row, loc[:, i]]
            tokens = outputs[:, :, 6].cumsum(1)[row, visits - 1]
            current.append(
                np.column_stack(
                    [
                        *[m[row, win] for m in (t.em, t.f1, t.hit, t.support)],
                        visits,
                        tokens,
                        charges(visits, tokens),
                    ]
                )
            )
            assert (loc[:, i] < visits).all()
        assert (outputs[:, :, 6] > 0).all()
        assert np.array_equal(t.ids[origin, order], take(t.ids, order))
        print(split, width, flush=True)
    base, calls, size, _ = data.base["fixed8"]
    current.append(np.column_stack([base, calls, size, charges(calls, size)]))
    values = np.stack(current, axis=1)
    assert values.shape == (len(row), len(MENU), len(METRICS))
    assert np.isfinite(values).all()
    for i, (width, action) in enumerate(MENU):
        a = values[:, i]
        summary.append(
            dict(
                width=width,
                action=action,
                n=len(row),
                late=late.sum(),
                late_hit=a[late, 2].mean(),
                **dict(zip(METRICS, a.mean(0), strict=True)),
            )
        )
    write("action_menu_" + split, summary)
    tmp = path(split).with_suffix(".tmp.npz")
    np.savez(
        tmp,
        values=values,
        rows=t.rows,
        prior=t.p,
        head=x,
        extra=x2,
        question=qsize,
        length=dsize,
        group=t.cluster,
        late=late,
    )
    tmp.replace(path(split))


def frontier(split):
    with np.load(path(split)) as f:
        table, late = f["values"], f["late"]
    rows = []
    for family, options in [
        ("widths", range(len(MENU))),
        (
            "only_full",
            [i for i, (s, _) in enumerate(MENU) if s in ("reference", "pointer", "full")],
        ),
        ("no_skip", range(1, len(MENU))),
        ("direct", [i for i, (_, a) in enumerate(MENU) if not a.startswith("two")]),
        ("fixed", [i for i, (_, a) in enumerate(MENU) if a.startswith("fixed") or a == "preview"]),
        (
            "one",
            [
                i
                for i, (_, a) in enumerate(MENU)
                if a in ("preview", "fixed1") or i == len(MENU) - 1
            ],
        ),
    ]:
        options = list(options)
        assert options[-1] == len(MENU) - 1
        z = table[:, options]
        for protected in (False, True):
            x, reference = observed(z[:, :, 1:3], -1, late if protected else None)
            for tol in (0.0, 0.01):
                threshold = reference.copy()
                threshold[:2] -= tol
                for field in ("charge", "tokens", "reads"):
                    if field != "charge" and family != "widths":
                        continue
                    costs = z[:, :, METRICS.index(field)]
                    for kind in ("static", "conditional"):
                        start = time.perf_counter()
                        ans = envelope(x, costs, threshold, kind)
                        selections = z[np.arange(len(z)), ans.support]
                        results = ans.probability @ selections.mean(axis=1)
                        freq = np.bincount(
                            ans.support.ravel(),
                            weights=np.repeat(ans.probability, len(z)) / len(z),
                            minlength=len(options),
                        )
                        assert results[METRICS.index(field)] - ans.lower < 2e-7
                        rows.append(
                            dict(
                                family=family,
                                policy=kind,
                                floor=tol,
                                protected=protected,
                                unit=field,
                                n=len(z),
                                num_choices=len(options),
                                lower=ans.lower,
                                upper=ans.upper,
                                gap=ans.upper - ans.lower,
                                iterations=ans.iterations,
                                seconds=time.perf_counter() - start,
                                offset=float(ans.price @ threshold),
                                price=json.dumps(ans.price.tolist()),
                                f1_floor=threshold[0],
                                hit_floor=threshold[1],
                                late_floor=threshold[2] if protected else 0,
                                late_hit=ans.probability @ selections[:, late, 2].mean(axis=1),
                                skips=freq[0] if options[0] == 0 else 0,
                                **dict(zip(METRICS, results, strict=True)),
                            )
                        )
        write("action_oracle_" + split, rows)
        print(split, family, len(rows), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("tune", "check", "test", "adv")
        if not path(job).exists():
            record(job)
        frontier(job)
