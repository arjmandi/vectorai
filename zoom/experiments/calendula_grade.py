"""Frozen offsets and separate label-aware impossibility bounds on all 72 score families."""

import sys

import numpy as np

from src.calendula import ADJUST, SETS, Margins, cases, ceiling
from src.calendula_grade import BASE, comparison, counts, detail, policies, targets, validate
from src.clover_grade import aggregate, summaries, verify
from src.data import RESULTS
from src.guten import check
from src.hibiscus_grade import policies as archive
from src.lilac import structure
from src.myrtle import labels
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .calendula_fit import ids, names
from .common import write
from .hibiscus_grade import prior

BOUNDS = ("n", "original", "global_best", "gain", "loss", "no_loss", "per_question")
LIMIT = ("margin", "short", "middle", "long", "common_safe")
EXTRA = ("detail", "scope", "denom", "unknown_count", "bound", "shared", "prevalence")


def baselines():
    with np.load(RESULTS / "hibiscus_archive_passages.npz") as f:
        d = {k: v for k, v in f.items() if k not in ("blocks", "edits")}
    verify(d)
    return [(archive(), d), *prior()]


def capture():
    from .calendula_fit import read
    from .lilac_inputs import dataset

    raw = dataset("test")
    y, u = cases(raw)
    groups = structure(raw)
    data = read()
    vote = data["votes"]
    record = aggregate(raw, vote.reshape(len(raw), 4, BASE))
    record.update(counts(raw, vote))
    check(np.array_equal(labels(raw), y))
    record["prevalence"] = np.array(
        [
            len(y),
            len(groups),
            sum(2 in v and -1 not in v for v in (y[list(g.values())] for g in groups.values())),
            *np.bincount(y + 1, minlength=4),
        ],
        "i",
    )
    bounds = []
    maxima = []
    for j, key in enumerate(names()):
        m = Margins.make(data["scores"][:, :, j])
        result, one = ceiling(m, y, u)
        check(np.array_equal(m.predictions(m.zero), vote[:, 1:, j, 0]))
        bounds.append([[r[k] for k in BOUNDS] for r in result])
        maxima.append([one[k] for k in LIMIT])
        if j % 12 == 11:
            print("sweep", j + 1, key, flush=True)
    record["bound"] = np.asarray(bounds, "i").reshape(len(names()), len(SETS), 4, len(BOUNDS))
    record["shared"] = np.asarray(maxima, "i")
    return record


def replay(d, old):
    extra = {k: d.pop(k) for k in EXTRA}
    verify(d)
    validate(d, extra)
    a = old[0][1]
    check(np.array_equal(a["values"][:, :, ids()], d["values"][:, :, :: len(ADJUST)]))
    check(np.array_equal(a["all_three"][:, ids()], d["all_three"][:, :: len(ADJUST)]))
    b = extra["bound"]
    check(b.shape == (72, len(SETS), 4, len(BOUNDS)) and (b >= 0).all())
    base = d["values"].sum(0)
    for i, k in enumerate((2, 3, 0)):
        check(np.array_equal(b[:, i, :3, 1], base[1:, :: len(ADJUST), k].T))
    check(np.array_equal(b[:, 0, 3, 1], d["all_three"][:, :: len(ADJUST), 1].sum(0)))
    check(np.array_equal(b[:, 3, :3, 1], extra["scope"].sum(0)[1:, :: len(ADJUST), 0].T))
    check(np.array_equal(b[..., 2], b[..., 1] + b[..., 3] - b[..., 4]))
    check((b[..., 1] <= b[..., 5]).all() and (b[..., 5] <= b[..., 2]).all())
    check((b[..., 2] <= b[..., 6]).all() and (b[..., 6] <= b[..., 0]).all())
    check((b[:, 0, :3, 2] >= base[1:, :, 2].reshape(3, 72, 6).max(2).T).all())
    body = []
    common = []
    for i, tag in enumerate(names()):
        common.append(dict(method=tag, **dict(zip(LIMIT, extra["shared"][i], strict=True))))
        for j, g in enumerate(SETS):
            for h, k in enumerate((48, 112, 224, "through")):
                body.append(
                    dict(method=tag, group=g, width=k, **dict(zip(BOUNDS, b[i, j, h], strict=True)))
                )
    profiles = table("calendula_prevalence")
    profiles.append(
        dict(part="test", **dict(zip(list(profiles[0])[1:], extra["prevalence"], strict=True)))
    )
    chosen = targets(names(), table("calendula_choice"), table("balsam_picks")[0]["history"])
    methods = policies(names())
    return dict(
        prevalence_all=profiles,
        bounds=body,
        shared=common,
        summary=summaries(methods, d, "test"),
        details=detail(methods, extra),
        paired=comparison([(methods, d), *old], extra, chosen),
    )


def execute(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "CALENDULA-PLAN",
        "CALENDULA-CORE",
        "CALENDULA-FIT-CODE",
        "CALENDULA-GRADE-CODE",
        "CALENDULA-SELECTED",
        "CALENDULA-PREDICTIONS",
        "HIBISCUS-ARCHIVE-GRADED",
        "HIBISCUS-GRADE-CODE",
        "BALSAM-SELECTED",
    )
    if act != "export":
        check_seals("CALENDULA-GRADED")
    path = RESULTS / "calendula_passages.npz"
    if act != "replay":
        data = capture()
        check(path.exists() or act == "export")
        print(act, save(path, data), flush=True)
    with np.load(path) as a:
        d = dict(a)
    out = replay(d, baselines())
    for k, rows in out.items():
        name = "calendula_" + k
        if act == "export":
            write(name, rows)
        check(table(name) == [{q: str(v) for q, v in r.items()} for r in rows])
        print(act, name, len(rows), flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
