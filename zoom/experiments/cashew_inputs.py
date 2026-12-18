"""Stage unmarked text and independently derive frozen parameters on the first queue alone."""

import json
import sys

from src.cashew import HOME, MODEL, STAGES, Parameters, path
from src.cherry import COLUMNS, MAIN, NAMES, Calibration
from src.data import squad
from src.guten import check
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals
from src.yew import ordered
from src.yew_record import fingerprint

from .cherry_fit import one
from .common import write
from .overtake_select import info, law
from .pansy_fit import labeled


def learn(export):
    obs, a, _, _ = one("tune")
    scores, correct, _ = labeled(obs, "tune")
    x = a[:, COLUMNS[NAMES.index(MAIN)]].copy()
    check(x.shape == (2048, 80) and int(correct.sum()) == 1879)
    fit, r = Calibration.fit(x[correct], scores[0, correct])
    (q,) = [t for t in table("cherry_check_calibration") if t["kind"] == MAIN]
    check(all(str(v) == q[k] for k, v in r.items()))
    left, right = law()
    check(
        [{k: str(v) for k, v in t.items()} for t in info((left, right))] == table("overtake_scores")
    )
    payload = dict(center=fit.center, scale=fit.scale, beta=fit.beta, true=left, false=right)
    Parameters.make(payload)
    check(export or MODEL.exists())
    sha = save(MODEL, payload)
    return dict(
        n=len(x),
        selected=int(correct.sum()),
        dim=x.shape[1],
        true=len(left),
        false=len(right),
        **r,
        bytes=MODEL.stat().st_size,
        sha=sha,
    )


def documents(stage, export):
    pilot = stage == "pilot"
    split = "tune" if pilot else stage
    data = squad(split)
    ix = ordered(split, data.ids, data.queries)
    if pilot:
        ix = ix[:17]
    docs = list(data.docs)
    asks = [data.queries[j] for j in ix]
    check(len(asks) == len(set(asks)))
    value = dict(documents=docs, questions=asks)
    (r,) = table("yew_" + stage + "_inputs")
    record = dict(
        stage=stage,
        n=len(asks),
        docs=len(docs),
        doc_hash=fingerprint(docs),
        question_hash=fingerprint(asks),
    )
    check(all(str(v) == r[k] for k, v in record.items()))
    f = path(stage)
    if export and not f.exists():
        f.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
    check(json.loads(f.read_text()) == value)
    return dict(record, sha=digest(f), bytes=f.stat().st_size)


def execute(act):
    check(act in ("export", "verify"))
    check_seals(
        "CASHEW-PLAN",
        "CASHEW-CORE",
        "CASHEW-INPUT-CODE",
        "CHERRY-CORE",
        "CHERRY-FIT-CODE",
        "CHERRY-CHECK-PREDICTED",
        "OVERTAKE-SELECT",
        "OVERTAKE-SELECT-CODE",
        "YEW-CAPTURE-CODE",
        "YEW-PILOT",
        "YEW-CHECK",
    )
    HOME.mkdir(exist_ok=True)
    export = act == "export"
    for tag, rows in (
        ("parameters", [learn(export)]),
        ("inputs", [documents(k, export) for k in STAGES]),
    ):
        name = "cashew_" + tag
        if export:
            write(name, rows)
        check([{k: str(v) for k, v in r.items()} for r in rows] == table(name))
        print(tag, rows, flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
