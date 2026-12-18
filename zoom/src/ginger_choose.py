"""Transfer independent decisions and nested screens without a path to the annotations."""

import numpy as np

from . import anise, fennel
from .chervil_field import EPS_LOG, METHODS, NONE, NULL, PRIMARY, decide
from .chervil_store import Entry
from .ginger import HOME, N, Source, load_np, public, rows
from .ginger_read import MODES, geometry
from .guten import check

P = len(fennel.NAMES)
LABELS = (*fennel.NAMES, *anise.POLICY)
TARGET = P + anise.FROZEN
ANSWER = METHODS.index(PRIMARY)
INDEX = np.r_[fennel.INDEX, fennel.INDEX[anise.POSITION]]
NESTED = np.r_[fennel.NESTED, anise.KEEP]
CUE = np.r_[fennel.CUE, anise.NARROW]
THREE = np.r_[np.ones(P, bool), np.all(anise.CAP <= 3, 1)]
DIRECT = np.array([p.control for p in fennel.POLICIES] + [c.control for c, method in anise.OPTIONS])


def path(mode, key):
    check(mode in MODES and key in ("scores", "paths"))
    return HOME / (mode + "-" + key + ".npz")


def stored(mode, key):
    return load_np(path(mode, key), public(mode + "_" + key)[0]["sha"])


def requests(mode):
    d = stored(mode, "scores")
    geo = geometry()
    check(np.array_equal(d["rows"], np.arange(N)))
    for j, r in enumerate(rows()):
        s = Source.make(r)
        a, b = geo["page_ptr"][j : j + 2]
        yield s, Entry.load("english", j, s.ids, geo["bits"][a:b], d, j)


def act(e, cuts):
    raw, score, diag = decide(e)
    check(np.array_equal(raw == NULL, score == NONE))
    check((raw[:, 0] >= -1).all() and (raw[:, 0] < len(e.src)).all())
    check((raw[:, 1] >= -3).all() and (raw[:, 1] < len(e.unit)).all())
    check(np.isfinite(score).all() and np.asarray(diag)[[1, 3]].max() <= EPS_LOG)
    issued = np.where(score >= cuts, raw, NULL)
    out, pages = fennel.panels(e, raw, issued)
    first = fennel.pack(out)
    fennel.audit(first, e.ids, pages["wide"].scope, pages["cue"].scope)
    extra, utility, indices = anise.screens(e, raw, issued, first)
    return dict(
        raw=raw,
        score=score,
        diag=diag,
        issued=issued,
        first=first,
        extra=extra,
        utility=utility,
        indices=indices,
    )


def merge(first, extra):
    z = np.full((len(LABELS), 3, 6, 2), -1, "i")
    z[:P, :, :3] = first
    z[P:] = extra
    return z


def frozen(mode):
    t = stored(mode, "paths")
    check(tuple(t["methods"]) == METHODS and tuple(t["screens"]) == LABELS)
    check(t["issued"].shape == t["score"].shape == t["raw"].shape == (N, len(METHODS), 2))
    check(np.array_equal(t["issued"], np.where(t["score"] >= t["cuts"], t["raw"], NULL)))
    check(t["first"].shape == (N, P, 3, 3, 2))
    check(t["extra"].shape == (N, len(anise.OPTIONS), 3, 6, 2))
    return t
