"""Independent, single-observation offers with a sealed development threshold."""

import sys
from fractions import Fraction

import numpy as np

from src.begonia_fit import predict
from src.begonia_offer import (
    MODES,
    SOURCES,
    choices,
    compare,
    issue,
    options,
    policies,
    requests,
    thresholds,
)
from src.calendula import Margins, cases
from src.guten import check
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .begonia_source import HOME, data, output
from .begonia_train import reopen
from .calendula_fit import names, read, scores
from .lilac_inputs import dataset

PATH = HOME / "votes.npz"


def refs(part):
    check_seals("BALSAM-SELECTED", "CALENDULA-GRADED", "HIBISCUS-ARCHIVE-DEV-VOTES")
    check([k["selected"] for k in table("balsam_picks")[:2]] == list(SOURCES.values())[:2])
    s = scores("dev") if part == "dev" else read()["scores"]
    labels = names()
    out = {k: s[:, :, labels.index(t)] for k, t in SOURCES.items()}
    y = data(part)
    repeat = np.diff(y["words"], axis=1) == 0
    check(all((np.diff(z.argmax(2), axis=1)[repeat] == 0).all() for z in out.values()))
    return out, y


def emissions(part):
    refs_, raw = refs(part)
    prior = requests()
    i = 0
    for m, s in predict(raw, reopen()):
        print(part, m.tag, flush=True)
        for q in options(m):
            check(prior[i] == q)
            b = s if q.source == "own" else refs_[q.source]
            z = compare(s, b)
            check(q.source != "own" or np.array_equal(z.argmax(2), s.argmax(2)))
            yield q, b.argmax(2).astype("u1"), z, raw["words"]
            i += 1
    check(i == len(prior))


def choose():
    y, u = cases(dataset("dev"))
    h = table("hibiscus_archive_dev_picks")[0]
    leader = np.array([int(h["ref" + str(i)]) for i in (48, 112, 224)])
    check(np.array_equal(leader, [113, 122, 123]))
    rows = []
    for q, _, z, _ in emissions("dev"):
        m = Margins.make(z)
        for vote in thresholds(m, y, u["groups"], leader):
            tag = q.policy(vote["mode"])
            rows.append(
                dict(
                    name=tag.name,
                    form=q.fit.form,
                    method=q.fit.method,
                    source=q.source,
                    setting=q.fit.setting,
                    paid=tag.paid,
                    posthoc=int(q.source.startswith("leader")),
                    **vote,
                )
            )
    return dict(thresholds=rows, picks=choices(rows))


def selections():
    check_seals("BEGONIA-SELECTED")
    rows = table("begonia_thresholds")
    picks = table("begonia_picks")
    check(choices(rows) == [dict(t, n=int(t["n"]), index=int(t["index"])) for t in picks])
    return rows, picks


def served():
    check_seals("BEGONIA-PREDICTIONS")
    (r,) = table("begonia_predictions")
    check(digest(PATH) == r["sha"])
    with np.load(PATH) as z:
        a = dict(z)
    check(list(a["names"]) == [t.name for t in policies()])
    return a


def serve(export):
    rows, _ = selections()
    outputs = []
    base = []
    binary = []
    receipt = []
    for q, a, z, words in emissions("test"):
        m = Margins.make(z)
        blank = Margins.make(np.repeat(z[:, :1], 4, axis=1))
        base.append(a)
        binary.append(z[:, :, :2].argmax(2).astype("u1"))
        for k in MODES:
            r = rows[len(outputs)]
            check(q.policy(k).name == r["name"] and k == r["mode"])
            t = Fraction(r["threshold"])
            p = issue(m, blank, t)
            check(k != "zero" or np.array_equal(p, z.argmax(2)))
            check(((p == 2) | (p == binary[-1])).all())
            same = np.diff(words, axis=1) == 0
            check((np.diff(p.astype(int), axis=1)[same] == 0).all())
            outputs.append(p)
            a1, a2, a3 = q.price()
            receipt.append(
                dict(
                    name=r["name"],
                    unknown=int((p[:, 1:] == 2).sum()),
                    qwen=a1,
                    adapters=a2,
                    prompts=a3,
                    reads=a1 + a2 + a3,
                    cut=m.cut(-t),
                    points=m.size,
                )
            )
    check(len(outputs) == len(rows))
    values = dict(
        votes=np.stack(outputs, axis=-1),
        original=np.stack(base, axis=-1),
        binary=np.stack(binary, axis=-1),
        names=np.asarray([r["name"] for r in rows]),
    )
    check(values["votes"].shape == (7240, 4, len(rows)))
    check(PATH.exists() or export)
    sha = save(PATH, values)
    return dict(
        predictions=[dict(n=len(values["votes"]), candidates=len(rows), sha=sha)], issue=receipt
    )


def execute(act):
    check(act in ("choose", "repeat", "export", "verify"))
    check_seals(
        "BEGONIA-PLAN", "BEGONIA-OFFER", "BEGONIA-DECISION", "BEGONIA-OBJECTIVE", "BEGONIA-TRAIN"
    )
    export = act in ("choose", "export")
    d = choose() if act in ("choose", "repeat") else serve(export)
    for k, v in d.items():
        output(k, v, export)


if __name__ == "__main__":
    execute(*sys.argv[1:])
