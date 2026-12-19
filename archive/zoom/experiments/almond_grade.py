"""Score signed predictions. Val sets thresholds and selects one legal policy per reader."""

import sys

from src.almond_read import MODES, stem
from src.guten import check
from src.velocity_store import check_seals

from .almond_decide import seal, tag
from .borage_grade import answer, visible
from .fennel_grade import grade


def run(mode, phase, action):
    seal(mode, phase, action)
    part, stage = phase.split("_")
    check(stage in ("qa", "display"))
    check_seals("ALMOND-GRADE-CODE", "BORAGE-GRADE-CODE", "CHERVIL-GRADE-CODE", "FENNEL-GRADE-CODE")
    if part == "eval":
        check_seals(*[tag(m, "val_display") for m in MODES], *[tag(m, "eval_views") for m in MODES])
    name = stem(mode)
    if stage == "qa":
        answer(part, action, name)
    else:
        grade(part, action, lambda k: visible(k, name), name)


if __name__ == "__main__":
    run(*sys.argv[1:])
