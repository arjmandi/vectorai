"""Independent fits and zero-label predictions on each frozen stream."""

import sys

from src.almond_read import MODES, adapted, stem
from src.borage import from_file, load_models, public, requests, thresholds
from src.guten import check
from src.velocity_store import check_seals

from .borage_fit import examples, fit
from .borage_score import decisions, observe
from .common import write
from .fennel_choose import accepted, from_saved, prescribe

PHASES = (
    "fit",
    "val_scores",
    "val_choices",
    "val_qa",
    "val_views",
    "val_display",
    "eval_scores",
    "eval_choices",
    "eval_views",
    "eval_qa",
    "eval_display",
)


def tag(mode, phase):
    check(mode in MODES and phase in PHASES)
    return (
        ("almond_" + mode + "_" + ("fitted" if phase == "fit" else phase)).upper().replace("_", "-")
    )


def seal(mode, phase, action):
    check(action in ("export", "verify", "replay"))
    part = phase.split("_")[0]
    check_seals(
        "ALMOND-READ-PLAN",
        "ALMOND-READ-CORE",
        "ALMOND-READ-CODE",
        "ALMOND-" + mode.upper() + "-READ-" + ("VALIDATION" if part == "eval" else "TRAIN"),
        "ALMOND-DECIDE-CODE",
        "BORAGE-FIT-CODE",
        "BORAGE-SCORE-CODE",
        "CHERVIL-CORE",
        "CHERVIL-FIT-CODE",
        "CHERVIL-STORE-CODE",
        "CHERVIL-DECIDE-CODE",
        "CARAWAY-SCOPES",
        "CARAWAY-RANKINGS",
        "FENNEL-CHOOSE-CODE",
        "FENNEL-CORE",
        *[tag(mode, key) for key in PHASES[: PHASES.index(phase)]],
    )
    if action != "export":
        check_seals(tag(mode, phase))


def run(mode, phase, action):
    check(action in ("export", "verify"))
    seal(mode, phase, action)
    name = stem(mode)
    if phase == "fit":
        rows = fit(*examples(adapted("fit", mode)), stem=name)
    else:
        part, stage = phase.split("_")
        check(stage in ("scores", "choices", "views"))
        if stage == "scores":
            z = observe(part, adapted(part, mode), stem=name)
        elif stage == "choices":
            z = decisions(part, requests(part, name), name)
        else:
            d = from_file(part, name)
            z = [prescribe(part, requests(part, name), d, accepted(d, thresholds(name)), name)]
        rows = {phase: z}
    for k, data in rows.items():
        if action == "export":
            write(name + "_" + k, data)
        check(public(k, name) == [{u: str(v) for u, v in row.items()} for row in data])
    if phase == "fit":
        load_models(name)
    elif stage == "scores":
        check(sum(1 for _ in requests(part, name)) == (887 if part == "val" else 7830))
    elif stage == "choices":
        from_file(part, name)
    else:
        from_saved(part, name)
    print("verified", mode, phase, action, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
