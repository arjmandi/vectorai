"""Protect the observation boundary before inspecting the price equation."""

from functools import partial

from src.reserve_grade import REFERENCES, confirm, inspect, queue
from src.snell import require
from src.velocity_store import check_seals

from .common import write
from .reader_replay import records
from .reserve_fit import models
from .reserve_select import rules
from .snell_test import public, run


def extra():
    n = inspect(records("reserve_residuals"))
    require(n == 3 * 5 * 13 * 8, "Missing histories")
    print("verified", n, "residual checks")
    return n


def rerun():
    jobs = rules()
    return public("reserve", jobs, REFERENCES, queue(jobs)) + extra()


def main():
    check_seals(
        "SNELL-PLAN",
        "SNELL-CORE-CODE",
        "SNELL-FIT-CODE",
        "SNELL-SELECT-CODE",
        "SNELL-TEST-CODE",
        "SNELL-TEST",
        "FUSION-TEST",
        "CHIME-TEST",
        "BEACON-PANEL",
        "BEACON-GRADE",
        "BEACON-TEST",
        "RESERVE-PLAN",
        "RESERVE-CORE-CODE",
        "RESERVE-FIT-CODE",
        "RESERVE-FIT",
        "RESERVE-SELECT-CODE",
        "RESERVE-SELECT",
        "RESERVE-TEST-CODE",
    )
    jobs = rules()
    rows = []
    run("reserve", jobs, models(), REFERENCES, queue(jobs), diagnose=partial(confirm, info=rows))
    write("reserve_residuals", rows)
    extra()


if __name__ == "__main__":
    main()
