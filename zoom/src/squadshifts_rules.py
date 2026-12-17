"""Declare all comparison keys, including which zero-depth words each may use."""

import numpy as np

from . import accord, capacity, dividend_policy, pledge, rescue_policy
from .beacon import full_fees, require
from .beacon_field import POWERS, SIZE
from .conduit_bench import ALL
from .conduit_policy import CURRENT, FREE, HYBRID, JOINT, MAIN, OLD, RANK, RETURN, TERMS, returned
from .fusion import Decision
from .verdict_policy import Answer

NO_PROPOSAL = "lift_trade_3_4_0_buffer"
INDEPENDENT = (
    rescue_policy.PRIMARY,
    NO_PROPOSAL,
    dividend_policy.PRIMARY,
    pledge.PRIMARY,
    "probability_50",
    accord.PRIMARY,
)
METHODS = (*JOINT, FREE, *INDEPENDENT)
QUOTED = (*dividend_policy.FREE, FREE)
RETURNED = {
    **{k: returned(k) for k in CURRENT},
    OLD: "equilibrium",
    **{k: "equilibrium" for k in INDEPENDENT[2:]},
    **{k: "main_locator" for k in INDEPENDENT[:2]},
    **dict(
        zip(
            dividend_policy.FREE,
            ("equilibrium", "equilibrium_locator", "step", "step_locator", "main"),
            strict=True,
        )
    ),
}
DEPTH = np.array([0 if k == FREE else int(k[-1]) for k in ALL], np.int64)
REFERENCE = "retrieval_8"
INDEX = ALL.index(REFERENCE)
VIEWS = ("simple", "span")
SELECTED = (
    MAIN,
    OLD,
    "simple_queue",
    "combined_queue",
    "budget_15_exchange",
    "budget_14_exchange",
    "span_half",
    "span_original",
    RANK,
    RETURN,
)
UNCERTAIN = tuple(k for k in JOINT if k not in HYBRID)
POLICY = tuple(k for k in METHODS if k not in HYBRID)


def layout():
    require(
        tuple(k for k in METHODS if k in CURRENT) == CURRENT
        and METHODS[0] == MAIN
        and capacity.PRIMARY == OLD
        and len(ALL) == len(set(ALL)) == 6346
        and FREE == ALL[-1]
        and np.array_equal(DEPTH[:9], np.arange(9))
        and set(METHODS) | set(QUOTED) == set(RETURNED)
        and len(set(METHODS)) == len(METHODS)
        and set(METHODS) & set(ALL) == {FREE}
        and set(SELECTED) <= set(JOINT),
        "Ambiguous menu",
    )


def restore(y, decision):
    layout()
    fee = full_fees(y)
    n = len(fee)
    matrix = decision["mask"]
    trace = decision["trace"]
    code = decision["code"]
    require(
        matrix.shape == trace.shape == code.shape == (len(METHODS), n)
        and matrix.dtype == code.dtype == np.uint8
        and trace.dtype == np.uint32,
        "Wrong actions",
    )
    items = {}
    for k, m, t, c in zip(METHODS, matrix, trace, code, strict=True):
        act = Decision(m, t, (fee * ((m[:, None] & POWERS) > 0)).sum(1))
        items[k] = Answer(act, c).checked(y)
        if k in TERMS:
            require(SIZE[m].sum() == n * TERMS[k] // 16, "Wrong full bill")
        if k == FREE:
            require(not m.any(), "Paid zero control")
    for a, b in ((OLD, RETURN), (MAIN, RANK)):
        require(
            np.array_equal(items[a].act.trace, items[b].act.trace)
            and np.array_equal(items[a].code, items[b].code),
            "Wrong counterfactual",
        )
    return items
