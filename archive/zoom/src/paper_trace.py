"""Hold the same learned edit predictions and feasible excerpt paths fixed."""

import csv
import hashlib
import io
from pathlib import Path

import numpy as np

LEVELS = ("short", "medium", "long")
LIMITS = (48, 112, 224)
SIZE = (360, 300, 240, 144, 176)
METHODS = (
    "selected",
    "direct",
    "similar_avg",
    "endpoints",
    "average",
    "one",
    "limit",
    "dense",
)
PROMPTS = ("qwen_original", "qwen_length")
LABELS = ("rule_validated", "llm_generated")
DIRECT = METHODS[1:6]
HOME = Path(__file__).resolve().parents[1] / "results"
FIL = HOME / "ladder_trace_choices.npz"
PANEL = HOME / "ladder_trace_scores.npz"


def need(ok, *args):
    if not ok:
        raise ValueError(args or ("Inconsistent paper audit",))


def stamp(x):
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def emit(name, records, action):
    need(action in ("export", "verify", "replay"))
    rows = list(records)
    need(rows and all(tuple(r) == tuple(rows[0]) for r in rows))
    s = io.StringIO(newline="")
    fp = csv.DictWriter(s, tuple(rows[0]), lineterminator="\n")
    fp.writeheader()
    fp.writerows(rows)
    out = HOME / ("ladder_trace_" + name + ".csv")
    if action == "export" and not out.exists():
        with out.open("xb") as f:
            f.write(s.getvalue().encode())
    if action == "replay":
        for x, y in zip(
            csv.DictReader(io.StringIO(s.getvalue())),
            csv.DictReader(io.StringIO(out.read_text())),
            strict=True,
        ):
            need(list(x) == list(y))
            for k in x:
                if x[k] != y[k]:
                    need(not x[k].lstrip("-").isdigit() or not y[k].lstrip("-").isdigit(), k)
                    need(np.isclose(float(x[k]), float(y[k]), atol=1e-8, rtol=2e-9), x[k], y[k])
    else:
        need(out.read_bytes() == s.getvalue().encode(), name)


def save(path, doc, action):
    need(action in ("export", "verify"))
    arrays = {k: np.asarray(x) for k, x in doc.items()}
    for k, x in arrays.items():
        need(x.dtype.kind in "Ubiuf" and (x.dtype.kind != "f" or np.isfinite(x).all()), k)
    if action == "export" and not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
    with np.load(path, allow_pickle=False) as z:
        need(set(arrays) == set(z.files))
        for k, x in arrays.items():
            y = z[k]
            need(y.dtype == x.dtype and np.array_equal(x, y), k)


def dense(g, d):
    """Signed incidence construction independent of the anchor factorization."""
    n = g.n
    a = np.zeros((g.m, n))
    edges = np.arange(g.m)
    a[edges, g.i] = -1
    a[edges, g.j] = 1
    x = a.T * g.w
    b = x @ np.asarray(d, float)
    lap = x @ a
    y = np.linalg.solve(lap + 1.0 / n, b)
    step = b / np.diag(lap) if n > 1 else np.zeros(n)
    return y, step - step.mean(), lap, b


def decide(case, spec):
    check = []
    paths = {}
    collection = case.values
    collection["difference.dense"] = []
    for j, state in enumerate(case.record.states):
        g = state.graph(6.0)
        d = case.forecasts["difference"][j]
        reference, step, lap, b = dense(g, d)
        collection["difference.dense"].append(reference)
        reduced = collection["difference.weighted"][j]
        current = collection["difference.similar_avg"][j]
        err = np.max(abs(reduced - reference))
        single = np.max(abs(current - step))
        residual = np.max(abs(lap @ reduced - b))
        need(np.isfinite([err, single, residual]).all())
        check.append([g.n, g.m, err, single, residual])
    selected = spec["selected"]
    for k in METHODS:
        if k in ("selected", "direct"):
            layout = spec[k]
        else:
            layout = dict(selected, add="difference." + k)
        p = case.choose(layout)
        need(len(p) == 3)
        need(case.record.paths.left[p[0], p[1]] and case.record.paths.right[p[1], p[2]])
        paths[k] = p
    return np.array(list(paths.values()), dtype=np.int32), np.array(check)


def phrases(body, refs, span=8):
    """Union of reference positions touched by an exact normalized n-gram."""
    need(isinstance(span, int) and span > 0)

    def grams(seq):
        return (tuple(seq[i : i + span]) for i in range(len(seq) - span + 1))

    source = set(grams(body))
    for ref in refs:
        mask = np.zeros(len(ref), bool)
        for i, x in enumerate(grams(ref)):
            if x in source:
                mask[i : i + span] = True
        yield [int(mask.sum()), len(ref)]


def check_picks(a):
    need(tuple(a["methods"]) == METHODS)
    n = sum(SIZE)
    need(np.array_equal(a["part"], np.repeat(np.arange(len(SIZE)), SIZE)))
    need(len(a["item"]) == len(set(a["item"])) == n)
    need(a["record"].shape == (n,) and a["record"].dtype.kind == "U")
    p, log = a["pick"], a["check"]
    need(p.shape == (n, len(METHODS), 3) and p.dtype.kind in "iu")
    need(log.shape == (n, 3, 5) and np.isfinite(log).all())
    need((p >= 0).all() and (p < log[:, None, :, 0]).all())
    need((log >= 0).all() and np.array_equal(log[:, :, :2], np.floor(log[:, :, :2])))
    return int(np.any(p[:, 0] != p[:, -1], -1).sum())


def check_panel(a, b):
    check_picks(a)
    for k in ("methods", "part", "item", "record"):
        need(np.array_equal(a[k], b[k]), k)
    need(tuple(b["prompts"]) == PROMPTS and tuple(b["labels"]) == LABELS)
    n = len(a["item"])
    need(b["source"].shape == (n,) and set(b["source"]) == {0, 1})
    need(b["textid"].shape == b["words"].shape == b["rl"].shape == a["pick"].shape)
    need(b["address"].shape == b["rl"].shape)
    need(np.all((b["words"] > 0) & (b["words"] <= np.array(LIMITS))))
    need(np.all(np.diff(b["words"].astype(int), axis=2) >= 0))
    need(np.array_equal(a["pick"] == a["pick"][:, :1], b["address"] == b["address"][:, :1]))
    need(b["coverage"].shape == (n, 3, 2))
    hits, total = b["coverage"].transpose(2, 0, 1)
    need(np.all((0 <= hits) & (hits <= total) & (total > 0)))
    need(b["row"].shape == (96,) and len(set(b["row"])) == 96)
    need(np.array_equal(b["row"], np.r_[0:33, 360:388, 660:682, 900:913]))
    need(b["generation"].shape == (96, 2, 3, 2))
    need(b["affected"].shape == (96, 2, 3))
    need(np.any(b["affected"], axis=(1, 2)).sum() == 24)
    old, new = np.moveaxis(b["generation"], 3, 0)
    need((old[~b["affected"]] == new[~b["affected"]]).all())
    for x in (b["rl"], b["generation"]):
        need(np.isfinite(x).all() and np.all((x >= 0) & (x <= 1)))
