"""Independent document-to-reference scores for the same public numerical panel."""

from itertools import product

import numpy as np

from .paper_trace import HOME, METHODS, PANEL, PROMPTS, need
from .paper_trace_report import draw, intervals, point

NAMES = (*METHODS[:3], *PROMPTS)
METRICS = ("cosine", "unique", "rr", "margin", "within_unique", "within_rr", "within_margin")
SOURCE = HOME / "ladder_meaning_base.npz"
REPEAT = HOME / "ladder_meaning_again.npz"
TOL = 5e-5


def compare(x, label):
    """Rank the correct reference within the specified cohort. Count ties adversely."""
    n = len(x)
    need(x.ndim == 4 and len(label) == n and x.shape[-1] == n and np.isfinite(x).all())
    need(abs(x).max() < 1.00001)
    actual = x[np.arange(n), :, :, np.arange(n)]
    scores = {"cosine": actual}
    for prefix, allowed in (
        ("", np.ones((n, n), bool)),
        ("within_", label[:, None] == label[None]),
    ):
        np.fill_diagonal(allowed, False)
        need(allowed.any(-1).all())
        rivals = np.where(allowed[:, None, None, :], x, -np.inf)
        rank = 1 + np.sum(rivals >= actual[..., None], axis=-1)
        scores[prefix + "unique"] = (rank == 1).astype(float)
        scores[prefix + "rr"] = 1.0 / rank
        scores[prefix + "margin"] = actual - rivals.max(-1)
    return scores


def cross(ref, output):
    need(ref.ndim == 3 and output.ndim == 4)
    need((len(ref), *ref.shape[1:]) == (len(output), *output.shape[2:]))
    for x in (ref, output):
        need(np.max(abs(np.linalg.norm(x, axis=-1) - 1)) < 2e-6)
    return np.einsum("qmkd,tkd->qmkt", output.astype(float), ref.astype(float))


def changes(x, y, label):
    a, b = compare(x, label), compare(y, label)
    both = [(str(k), float(np.max(abs(a[k] - b[k]))), int((a[k] != b[k]).sum())) for k in METRICS]
    return both


def panel():
    with np.load(PANEL, allow_pickle=False) as f:
        idx = f["row"]
        cohort = f["source"][idx]
        coverage = f["coverage"][idx, 1]
        high = 2 * coverage[:, 0] >= coverage[:, 1]
        need(len(idx) == 96 and high.sum() == 32 and np.array_equal(high, cohort == 0))
        return f["item"][idx], cohort, high


def read():
    names, cohort, high = panel()
    reports = []
    data = []
    for path in (SOURCE, REPEAT):
        with np.load(path, allow_pickle=False) as f:
            need(tuple(f["methods"]) == NAMES and np.array_equal(f["item"], names))
            scores = f["cos"]
            need(scores.shape == (96, len(NAMES), 3, 96))
            check = np.max(abs(f["old"] - compare(scores, cohort)["cosine"][:, :2]))
            need(check < TOL)
            reports.append(dict(measure=path.stem, reference="previous", largest=check, changed=""))
            data.append(scores)
    err = np.max(abs(data[0] - data[1]))
    need(err < TOL)
    reports.append(dict(measure="all", reference="first_pass", largest=err, changed=""))
    for metric, maxdiff, moved in changes(*data, cohort):
        reports.append(dict(measure=metric, reference="first_pass", largest=maxdiff, changed=moved))
    return compare(data[0], cohort), high, reports


def report(scores, high):
    means, paired, parts = [], [], []
    for z, (subset, keep) in enumerate(
        (("all", np.ones(len(high), bool)), ("at_least_half", high), ("below_half", ~high))
    ):
        for metric, arr in scores.items():
            n = int(keep.sum())
            data = draw(100 * arr[keep], 291107 + z)
            meta = dict(subset=subset, n=n, metric=metric, draws=len(data) - 1)
            for i, k in enumerate(NAMES):
                u = point(data[:, i])[0]
                means.append(dict(**meta, method=k, macro=u[0], short=u[1], medium=u[2], long=u[3]))
            for a, b in [
                ("selected", "similar_avg"),
                ("selected", "direct"),
                *product(NAMES[:3], PROMPTS),
            ]:
                x, y = data[:, NAMES.index(a)], data[:, NAMES.index(b)]
                paired.extend(intervals(meta, a, b, x, y))
            for mid in ("similar_avg", "direct"):
                x, y, w = [data[:, NAMES.index(k)] for k in ("selected", mid, "qwen_length")]
                a, b, c = point(x - w), point(x - y), point(y - w)
                need(np.max(abs(a - b - c)) < 1e-10)
                for j, k in enumerate(("macro", "short", "medium", "long")):
                    info = {}
                    for stem, p in (("total", a), ("change", b), ("remaining", c)):
                        lo, hi = np.quantile(p[1:, j], [0.025, 0.975])
                        info.update({stem: p[0, j], stem + "_lo": lo, stem + "_hi": hi})
                    parts.append(dict(**meta, level=k, middle=mid, **info))
    return dict(means=means, paired=paired, decomposition=parts)
