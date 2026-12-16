"""Check the charge decisions independently by scoring every relevant cardinality."""

import numpy as np

from .enumeration_price import DELTA, unique
from .tally_choice import LEVELS


def enumerated(request, panel, prior, price):
    scores, empty = panel.probabilities(prior)
    order = np.argsort(-scores, kind="stable")
    if len(order) == 0:
        return ()
    truth = scores[order].astype(np.longdouble)
    all_values = np.r_[
        np.longdouble(empty), truth.cumsum() - np.longdouble(price) * np.arange(len(truth))
    ]
    n = int(np.argmax(all_values))
    return unique(request, panel.spans[order[:n]])


def checked(dec, request, raw):
    if dec.path:
        return dec.decide(request, raw), None
    panel, prior = dec.menu(request, raw)
    menu = dec.read(request, panel, prior)
    for name in LEVELS:
        ref = enumerated(request, panel, prior, round(dec.price + DELTA[name], 3))
        if menu[name] != ref:
            raise ArithmeticError("Distinct optimum in cardinality scan")
    return menu, (panel, prior)
