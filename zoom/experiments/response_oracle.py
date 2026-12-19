"""Public numerical replay of the finite menu upper bounds."""

import sys

import numpy as np

from src.novel_control_data import CAPS
from src.response_audit import check
from src.response_oracle import route_panel
from src.response_score import groups
from src.velocity_store import check_seals

from .response_io import emit
from .response_report import saved, subsets


def union_menu(labels):
    out = groups(labels)
    out["all_response"] = np.r_[
        out["all_packed_response"], out["response_means"], out["response_center"]
    ]
    check(len(out["all_response"]) == 216)
    return out


def evaluate():
    rank = saved("rank")
    options = union_menu(rank["labels"])
    hidden = int(options["hidden"][0])
    parts = list(subsets(rank))
    names = ("first", "any3", "complete8", "complete32")
    index = [list(rank["fields"]).index(k) for k in names]
    yield from route_panel(rank["values"][:, :, index], options, hidden, parts, "rank", names)
    for stage, levels in CAPS.items():
        data = saved(stage)
        check(np.array_equal(rank["labels"][: len(data["labels"])], data["labels"]))
        check(np.array_equal(rank["required"], data["required"]))
        ok = data["hits"] == data["required"][:, None, None]
        yield from route_panel(ok, options, hidden, parts, stage, levels)


def run(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals("RESPONSE-GRADED", "RESPONSE-FULL-PLAN", "RESPONSE-REPORT", "RESPONSE-ORACLE-CODE")
    if mode != "export":
        check_seals("RESPONSE-ORACLE")
    table = list(evaluate())
    emit("oracle", table, mode)
    for r in table:
        if (
            r["part"] == "all"
            and r["outcome"] == "any3"
            and r["menu"] in ("all_response", "all_packed_response")
        ):
            print(mode, r["menu"], r["best"], r["possible"], r["reference"])


if __name__ == "__main__":
    run(sys.argv[1])
