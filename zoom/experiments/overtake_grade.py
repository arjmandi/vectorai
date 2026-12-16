"""The result of pricing only those rivals that could replace the leading answer."""

import sys

from src.beacon import require
from src.overtake_trial import EXPANDED, FIXED, MATCH, NAMES, PRECEDING
from src.quotation_benchmark import Comparison
from src.velocity_store import check_seals

from .quotation_benchmark import certify, results

TRIAL = Comparison(NAMES + MATCH, FIXED, EXPANDED, PRECEDING)


def main():
    if len(sys.argv) == 1:
        from .overtake_service import restore

        check_seals(
            "OVERTAKE-PLAN",
            "OVERTAKE-SELECT-CODE",
            "OVERTAKE-SELECT",
            "OVERTAKE-SERVICE-CODE",
            "OVERTAKE-SERVICE",
            "OVERTAKE-GRADE-CODE",
            "TILT-GRADE",
            "TILT-GRADE-CODE",
            "BEACON-GRADE",
            "CROSSING-GRADE",
        )
        certify("overtake", TRIAL, restore, "tilt")
        results("overtake", TRIAL, "tilt", True)
    else:
        require(sys.argv[1:] == ["verify"], "Usage: omit arguments to score, verify to replay")
        results("overtake", TRIAL, "tilt")


if __name__ == "__main__":
    main()
