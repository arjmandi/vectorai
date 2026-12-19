"""Compose three frozen single-question forecasts from public-edition text and proposals."""

import sys
import time

import numpy as np

from src.edge_data import digest
from src.role_features import HOME
from src.role_grade import PRIMARY
from src.subjects import CHOICES, LIMIT, Vocabulary
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .influence_eval import read_all
from .influence_fit import restore as local
from .influence_panel import matrix, read_panel
from .influence_test import choices, store
from .role_panel import get
from .subjects_fit import predict, restore, rows
from .volume_data import full

DEPTH = (0, 24, 64)
TABLES = ("exact", "loose")


def file(b):
    if b not in titles("val") + titles("test"):
        raise ValueError("Check evaluation edition")
    return HOME / f"subjects-{b}.npz"


def plans():
    t = {cfg.depth: cfg for cfg in choices() if cfg.method == "local" and cfg.depth in DEPTH}
    if set(t) != {24, 64}:
        raise ValueError("Incorrect base menu")
    return t


def inputs(b, models, data, plan, frozen=None):
    begin = time.perf_counter()
    x = full(b)
    want = data["title"] == b
    ids, s = (data[key][want] for key in ("ids", PRIMARY))
    n = len(s)
    voc = Vocabulary.write(x["docs"])
    if len(voc.terms) != LIMIT:
        raise ValueError("Unexpected dictionary size")
    built = time.perf_counter()
    block = []
    for q, key, z in zip(x["questions"], ids, s, strict=True):
        t, head = voc.inputs(q, key, z)
        block.append(t)
    design = np.vstack(block)
    out = {}
    for name in CHOICES:
        cols = np.ascontiguousarray(design[:, :head]) if name == "names" else design
        out[name] = predict(models[name], cols).reshape(n, LIMIT)
    for name, match in zip(TABLES, (voc.exact, voc.loose), strict=True):
        out[name] = np.packbits(match.T[ids], axis=2)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("Invalid forecast")
    forecast = time.perf_counter()
    out["base0"] = s
    if frozen is None:
        if b not in titles("val"):
            raise ValueError("Development only")
        _, trained = local(b % 4)
        with read_panel(b) as panel:
            for d, cfg in plan.items():
                delta = predict(trained["local"], matrix(panel, d, "local")).reshape(s.shape)
                out["base" + str(d)] = cfg.scores(s, delta)
    else:
        if b not in titles("test"):
            raise ValueError("Test only")
        np.testing.assert_array_equal(s, frozen["plain_0"])
        for d, cfg in plan.items():
            out["base" + str(d)] = frozen[cfg.key]
    cost = time.perf_counter()
    dest = file(b)
    store(dest, out)
    return dict(
        book=b,
        n=n,
        terms=LIMIT,
        docs=voc.exact.shape[1],
        dictionary=built - begin,
        estimated=forecast - built,
        control=cost - forecast,
        bytes=dest.stat().st_size,
        sha256=digest(dest),
    )


def source(split):
    key = split + "_read"
    verify("SUBJECTS-" + split.upper() + ".sha256", ("results/subjects_" + key + ".csv",))
    data = get(split)
    records = rows(key)
    if tuple(int(r["book"]) for r in records) != titles(split):
        raise ValueError("Check editions")
    panel = {}
    for r in records:
        b = int(r["book"])
        p = file(b)
        if digest(p) != r["sha256"]:
            raise ValueError("Changed inputs")
        with np.load(p, allow_pickle=False) as t:
            np.testing.assert_array_equal(t["base0"], data[PRIMARY][data["title"] == b])
            panel[b] = dict(t)
    return data, panel


def main(split):
    if split not in ("val", "test"):
        raise ValueError("No matching task")
    for key in ("SUBJECTS-HISTORY", "SUBJECTS-LEARN", "SUBJECTS-OBSERVE", "INFLUENCE-SAMPLES"):
        verify(key + ".sha256")
    models = restore()
    plan = plans()
    data = get(split)
    archive = read_all(choices()) if split == "test" else [None] * len(titles(split))
    log = []
    try:
        for b, f in zip(titles(split), archive, strict=True):
            info = inputs(b, models, data, plan, f)
            log.append(info)
            print(b, info["n"], round(info["dictionary"] + info["estimated"], 3), flush=True)
    finally:
        for a in archive:
            if a is not None:
                a.close()
    write("subjects_" + split + "_read", log)


if __name__ == "__main__":
    main(*sys.argv[1:])
