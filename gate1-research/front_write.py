"""An embedding-only development writer. The full residual stays on the writer side."""

from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from angular_wire import write
from counter_screen import PROFILE
from drop_planes import responses
from inverse_front import optimize
from modifier_wire import write as redirect
from qa_head import norm
from surface_observe import votes
from turn_trial import bytecheck

STYLES = ("base", "checked")
RATES = (448, 512)


def replace_rows(g, x, u, est, proposal, d, p):
    site = np.flatnonzero(est != proposal)
    a, b = g.copy(), x.copy()
    if len(site):
        direction = d[proposal[site]]
        center = norm(0.10 * u[site] + 0.90 * direction)
        a[site] = votes(proposal[site, None], np.ones((len(site), 1)), p)
        b[site] = responses(a[site], center, d, p)
    return a, b


def observe(h, m, p, d):
    t0 = clock()
    data = inputs(h, m, p, d, False)
    g, x, est = angular(data, p, d, 2.0, 0.90, 1.0)
    prior = clock() - t0
    start = clock()
    proposal, history = optimize(h, m, p, est, policy="both")
    a, b = replace_rows(g, x, data[0], est, proposal, d, p)
    extra = clock() - start
    return dict(base=(g, x, est, prior), checked=(a, b, proposal, prior + extra)), dict(
        **history, changed=int((est != proposal).sum()), moved=int((g != a).sum()), extra_s=extra
    )


def encode(g, x, p, bank, cap):
    start = clock()
    orig, rate = write(p, g, x, cap, **PROFILE)
    w, meta = redirect(orig, p, bank, x, 0, "frequency")
    if len(w) != cap or w[32:] != orig[32:] or meta["unused"]:
        raise ValueError("Uncharged substitution")
    bytecheck(dict(rate=rate), cap)
    return w, rate, clock() - start
