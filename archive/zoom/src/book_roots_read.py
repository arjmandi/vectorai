"""Blind readout, direct interventions and generated-score envelopes."""

import time

import numpy as np

from .book_roots import NODES, SPANS, check, stamp, unpack
from .native import extension
from .novel_control_data import CAPS
from .novel_control_place import Display
from .response_display import mode_layout

PRIMARY = "generated33"
FIXED = ("cosine", "weighted", "once", "fixed24", PRIMARY)
DIRECT = ("cosine", "weighted", "once")
NUMERIC = ("fixed24", "analytic_limit", "known_continuous", *[f"known{r}" for r in NODES])
RAWDIRECT = (
    "unpacked",
    "book_bm",
    "book_dense",
    "book_late",
    "book_mixed",
    "book_fusion",
    "tree",
    "path",
    "cross_bare",
    "cross_ettin400",
    "cross_large_local",
    "cross_both_local",
)
COARSE = tuple(k + f"_s{s}" for s in SPANS[1:] for k in FIXED)
GRIDS = tuple(k + str(r) for r in NODES for k in ("sparse", "known"))
ADDED = (
    "analytic_limit",
    "known_continuous",
    "sparse_continuous",
    "regression",
    "single_ddim",
    "misplaced",
)
MODEL = FIXED + ADDED + GRIDS + COARSE
PROBES = (1.0e-10, 1.0e-5)
MISS = 65535
CAP = 4096


def verify_labels():
    k = MODEL + RAWDIRECT
    check(len(set(k)) == len(k) and len(MODEL) == 44 and len(RAWDIRECT) == 12)


def rank(ids, x, m):
    n, k = x.shape
    check(0 < k <= m < MISS and x.shape == ids.shape and np.isfinite(x).all())
    check((ids >= 0).all() and (ids < m).all())
    # Most inputs are already in document order. Preserve the same tie rule everywhere.
    if (ids[:, 1:] > ids[:, :-1]).all():
        order = np.argsort(-x, axis=1, kind="stable")
    else:
        order = np.lexsort((ids, -x), axis=1)
    p = np.full((n, 32), MISS, "H")
    p[:, : min(k, 32)] = np.take_along_axis(ids, order[:, :32], axis=1)
    return p


class Record:
    def __init__(self, book, words, n, labels):
        self.book = book
        self.words = words
        self.labels = labels
        self.n = n
        self.caps = mode_layout(n)
        self.place = extension("novel_control").place
        self.paths = {}
        self.layout = {}
        self.cost = []
        self.summary = []
        self.draws = {}
        self.proofs = []

    def add(self, key, scores, anchors, seconds, reference=None):
        check(key in self.labels and key not in self.paths)
        x = np.asarray(scores)
        check(x.shape[0] == self.n)
        idx = np.broadcast_to(anchors, x.shape).astype("i", copy=False)
        tic = time.perf_counter()
        order = rank(idx, x, len(self.words))
        self.paths[key] = order
        self.layout[key] = {
            s: self.place(idx, x.astype("d", copy=False), self.words, bounds)
            for s, bounds in self.caps.items()
        }
        end = time.perf_counter()
        self.cost.append(
            dict(book=self.book, method=key, score_seconds=seconds, rank_display_seconds=end - tic)
        )
        if reference is None:
            err = mae = rmse = ""
        else:
            diff = x.astype(float) - reference
            err = abs(diff).max()
            mae = abs(diff).mean()
            rmse = np.sqrt(np.mean(diff**2))
        self.summary.append(
            dict(
                book=self.book,
                method=key,
                n=len(x),
                cells=x.shape[1],
                values=x.size,
                score_type=x.dtype.name,
                min=x.min(),
                max=x.max(),
                maximum_error=err,
                mean_error=mae,
                rms_error=rmse,
                score_sha=stamp(dict(x=x)),
            )
        )

    def pack(self):
        names = self.labels
        check(set(names) == set(self.paths))
        out = dict(labels=np.asarray(names), orders=np.stack([self.paths[k] for k in names]))
        for stage in self.caps:
            keys, price = zip(*(self.layout[k][stage] for k in names), strict=True)
            out[stage + "_release"] = np.concatenate(keys)
            out[stage + "_stop"] = np.cumsum([0, *map(len, keys)])
            out[stage + "_cost"] = np.stack(price)
        if self.draws:
            out.update(self.draws)
        return out


def display(panel, stage):
    cycles = panel[stage + "_stop"]
    data = panel[stage + "_release"]
    price = panel[stage + "_cost"]
    labels = tuple(panel["labels"])
    check(len(cycles) == len(labels) + 1 and cycles[0] == 0 and cycles[-1] == len(data))
    check((np.diff(cycles) >= 0).all() and price.shape[0] == len(labels))
    lists = [data[i:j] for i, j in zip(cycles[:-1], cycles[1:], strict=True)]
    kinds = tuple(
        "archived"
        if k in RAWDIRECT[1:]
        else "uncompressed"
        if k == "unpacked"
        else "coarse"
        if k in COARSE
        else "direct"
        if k in DIRECT
        else "numerical"
        if k in NUMERIC
        else "nonlinear"
        for k in labels
    )
    limits = mode_layout(price.shape[1])[stage]
    check(stage in CAPS and price.shape[1:] == limits.shape)
    return Display(labels, kinds, lists, price, limits)


def measured(f, *args):
    begin = time.perf_counter()
    x = f(*args)
    return x, time.perf_counter() - begin


def original_grid(field, c, r):
    table = field.basis(r)
    if c.size // 9 * r <= 4194304:
        return field.solve_grid(c @ table)
    a = c.reshape(-1, 9)
    step = 4194304 // r
    return np.concatenate(
        [field.solve_grid(a[i : i + step] @ table) for i in range(0, len(a), step)]
    ).reshape(c.shape[:-1])


def actual_limit(bias, weight):
    """High precision iteration. Check a contraction residual, not an iteration label."""
    a = bias.astype(float)
    z = np.zeros(a.shape[:-1])
    w = weight.astype(float)
    check(float(w.sum()) <= 1.000001 and (w > 0).all())
    for _ in range(51):
        z = np.tanh(a + 0.45 * z[..., None]) @ w
    after = np.tanh(a + 0.45 * z[..., None]) @ w
    check(abs(after - z).max() < 2e-15)
    return z


def compact(b, record, query, modules, model, regression):
    field, mem = modules
    core = extension("book_roots")
    verify_labels()
    n = len(query)
    out = Record(b, record["words"], n, MODEL)
    clock = []
    for span in SPANS:
        k = "" if span == 1 else f"_s{span}"
        level = unpack(record, mem, span)
        anchors = level.anchors
        (s, bias), t = measured(level.params, query)
        out.add("cosine" + k, s, anchors, t)
        ref, elapsed = measured(field.exact_root, bias)
        out.add("fixed24" + k, ref, anchors, elapsed)
        weighted, cost = measured(lambda bias=bias: bias @ field.WEIGHTS)
        out.add("weighted" + k, weighted, anchors, cost)
        step, cost = measured(field.exact_root, bias, 1)
        out.add("once" + k, step, anchors, cost, ref)
        c, time_generate = measured(field.generate, model, bias)
        z, time_grid = measured(original_grid, field, c, 33)
        out.add(PRIMARY + k, z, anchors, time_generate + time_grid, ref)
        clock.append(
            dict(
                book=b,
                span=span,
                params=t,
                generation=time_generate,
                grid=time_grid,
                bound=0.0,
                sweep=0.0,
            )
        )
        if span != 1:
            continue
        check(np.array_equal(anchors, np.arange(len(record["words"]))))
        # Execute the shipped driver without modifying its seed, batching or precision.
        check(np.array_equal(z, field.neural_root(model, bias)), b, "legacy")
        real, sec = measured(actual_limit, bias, field.WEIGHTS)
        out.add("analytic_limit", real, anchors, sec, ref)
        base = bias.reshape(-1, 4)
        cg = c.reshape(-1, 9)
        for key, fn in [
            (
                "regression",
                lambda bias=bias: original_grid(field, field.regress(regression, bias), 33),
            ),
            ("single_ddim", lambda bias=bias: field.neural_root(model, bias, 33, 1)),
            ("misplaced", lambda bias=bias: field.neural_root(model, np.roll(bias, 1, axis=1), 33)),
        ]:
            target, sec = measured(fn)
            out.add(key, target, anchors, sec, real)
        proof, t_bounds = measured(core.limits, cg)
        check(np.isfinite(proof).all())
        center, slope, curve, amp = proof.T
        check((slope >= 0).all() and (curve >= 0).all() and (amp >= 1).all())
        sweep_cost = 0.0
        for j, tolerance in enumerate(PROBES):
            (witness, possible, price), elapsed = measured(
                core.sweep, cg, len(anchors), tolerance, CAP
            )
            sweep_cost += elapsed
            check(
                witness.shape == possible.shape == s.shape
                and (witness.astype(bool) <= possible).all()
            )
            check(np.all(np.sum(possible, axis=1) >= 3))
            prefix = "ideal" if j == 0 else "loose"
            out.draws[prefix + "_witness"] = witness
            out.draws[prefix + "_possible"] = possible
            out.draws[prefix + "_price"] = price
            if j:
                check((possible >= out.draws["ideal_possible"]).all())
            out.proofs.append(
                dict(
                    book=b,
                    band=prefix,
                    tolerance=tolerance,
                    coefficients=stamp(dict(c=c)),
                    questions=n,
                    cells=len(anchors),
                    max_coefficient=abs(c).max(),
                    max_slope=slope.max(),
                    max_curve=curve.max(),
                    max_amplification=amp.max(),
                    whole_cells=n * len(anchors),
                    witnessed=(witness > 0).sum(),
                    possible=possible.sum(),
                    unresolved=price[:, 5].sum(),
                    sparse_solves=price[:, 0].sum(),
                    explicit_rows=price[:, 1].sum(),
                    logical_nodes=price[:, 2].sum(),
                    sampled_nodes=32 * price[:, 0].sum(),
                    furthest_start=price[:, 3].max(),
                )
            )

        # Test all scored probes against both the continuous and the top-three enclosures.
        def allowed(ids, which, check_key=b):
            check(ids.shape == (n, 3))
            check(np.take_along_axis(out.draws[which + "_possible"], ids, axis=1).all(), check_key)

        allowed(out.paths[PRIMARY][:, :3], "loose")
        parity = []
        for r in (0, *NODES):
            for known, a, k0 in ((False, cg, "sparse"), (True, base, "known")):
                key = k0 + (str(r) if r else "_continuous")
                vec, sec = measured(core.sample, a, r, known)
                out.add(key, vec.reshape(n, -1), anchors, sec, real)
                if known:
                    continue
                if r == 0:
                    check(np.array_equal(vec, center))
                    continue
                allowed(out.paths[key][:, :3], "ideal")
                max_drift = abs(vec - center)
                relative = max_drift / (amp * (curve / (2 * (r - 1) ** 2) + 2 * PROBES[0]))
                check(relative.max() <= 1, b, r)
                if r == 33:
                    ix = slice(None)
                    legacy = z.ravel()
                else:
                    ix = np.linspace(0, len(cg) - 1, 16, dtype=int)
                    legacy = original_grid(field, cg[ix], r)
                gap = abs(legacy.astype(float) - vec[ix])
                relative_legacy = gap / (amp[ix] * sum(PROBES))
                check(relative_legacy.max() <= 1, b, r, "float")
                parity.append(
                    dict(
                        book=b,
                        nodes=r,
                        cells=len(vec),
                        logical=len(vec) * r,
                        queried=len(vec) * 32,
                        explicit=len(legacy) * r,
                        checked=len(legacy),
                        max_error=gap.max(),
                        max_error_fraction=relative_legacy.max(),
                        max_to_continuous=max_drift.max(),
                        max_bound_fraction=relative.max(),
                    )
                )
        clock[0].update(bound=t_bounds, sweep=sweep_cost)
    return out, clock, parity
