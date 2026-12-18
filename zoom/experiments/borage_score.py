"""Issue all endpoint, source and screen hypotheses without any access to grading."""

import sys
from itertools import groupby
from time import perf_counter as clock

import numpy as np

from src.borage import choice_path, from_file, load_models, public, requests, score_path, thresholds
from src.chervil import assemble
from src.chervil_field import EPS_LOG, METHODS, NONE, NULL, PRIMARY, decide
from src.chervil_store import SourceRows, capture
from src.cumin_read import adapted
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .fennel_choose import accepted, from_saved, prescribe


def observe(part, stream, encoder=assemble, stem="borage"):
    models = load_models(stem)
    start = clock()
    rows = []
    for name, records in groupby(stream, lambda e: e.shard):
        block = []
        for p in records:
            block.append((SourceRows.from_page(p), encoder(p)))
            if len(block) % 250 == 0:
                print(part, name, len(block), round(clock() - start, 3), flush=True)
        obs = capture(models, block)
        f = score_path(part, name, stem)
        h = save(f, obs)
        rows.append(
            dict(
                shard=name,
                n=len(obs["rows"]),
                parents=len(obs["pc"]),
                guesses=len(obs["ps"]),
                primary=int(obs["primary"].sum()),
                empty=int(np.count_nonzero(np.diff(obs["answers"]) == 0)),
                bytes=f.stat().st_size,
                sha=h,
            )
        )
        del block, obs
    return rows


def decisions(part, stream, stem="borage"):
    choices, scores, diag = [], [], []
    for i, e in enumerate(stream):
        x, y, v = decide(e)
        check(
            np.array_equal(x == NULL, y == NONE)
            and (x[:, 0] >= -1).all()
            and (x[:, 0] < len(e.src)).all()
            and (x[:, 1] >= -3).all()
            and (x[:, 1] < len(e.unit)).all()
        )
        choices.append(x)
        scores.append(y)
        diag.append(v)
        if (i + 1) % 500 == 0:
            print(part, i + 1, flush=True)
    d = np.stack(diag)
    out = dict(choices=np.stack(choices), scores=np.stack(scores), methods=np.array(METHODS))
    if part == "eval":
        out["issued"] = accepted(out, thresholds(stem))
    f = choice_path(part, stem)
    h = save(f, out)
    check(len(choices) == (887 if part == "val" else 7830) and d[:, [1, 3]].max() <= EPS_LOG)
    return [
        dict(
            part=part,
            n=len(choices),
            primary=PRIMARY,
            policies=len(METHODS),
            max_half_it=int(d[:, 0].max()),
            max_strong_it=int(d[:, 2].max()),
            max_half_err=d[:, 1].max(),
            max_strong_err=d[:, 3].max(),
            bytes=f.stat().st_size,
            sha=h,
        )
    ]


def run(part, stage, action):
    check(
        part in ("val", "eval")
        and stage in ("scores", "choices", "views")
        and action in ("export", "verify")
    )
    check_seals(
        "BORAGE-PLAN",
        "BORAGE-FIT-CODE",
        "BORAGE-FITTED",
        "BORAGE-SCORE-CODE",
        "CUMIN-READ-" + ("TRAIN" if part == "val" else "VALIDATION"),
        "CHERVIL-CORE",
        "CHERVIL-STORE-CODE",
        "CHERVIL-DECIDE-CODE",
        "FENNEL-CHOOSE-CODE",
        "FENNEL-CORE",
    )
    name = part + "_" + stage
    if action == "verify":
        check_seals("BORAGE-" + name.replace("_", "-").upper())
    if stage != "scores":
        check_seals("BORAGE-" + part.upper() + "-SCORES")
    if stage == "scores":
        info = observe(part, adapted(part))
    else:
        if part == "eval" or stage == "views":
            check_seals("BORAGE-VAL-QA")
        if stage == "choices":
            info = decisions(part, requests(part))
        else:
            check_seals("BORAGE-" + part.upper() + "-CHOICES")
            d = from_file(part)
            info = [prescribe(part, requests(part), d, accepted(d, thresholds()), "borage")]
    if action == "export":
        write("borage_" + name, info)
    check(public(name) == [{k: str(v) for k, v in row.items()} for row in info])
    if stage == "scores":
        check(sum(1 for _ in requests(part)) == (887 if part == "val" else 7830))
    elif stage == "choices":
        from_file(part)
    else:
        from_saved(part, "borage")
    print("verified", part, stage, action, len(info))


if __name__ == "__main__":
    run(*sys.argv[1:])
