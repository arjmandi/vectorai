"""Trace all historical weights on the same screens and remove only earlier observations."""

import sys

import numpy as np

from src.balsam import MODES, count_views, families, interventions, select
from src.data import CACHE
from src.guten import check
from src.hibiscus_fit import matrices, menu, predict
from src.lavender_fit import Supervision
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .hibiscus_fit import data, predictions
from .lilac_inputs import dataset


def selection():
    return select(dataset("dev"), predictions("archive", "dev")["votes"])


def path():
    return CACHE / "hibiscus" / "balsam.npz"


def read():
    check_seals("BALSAM-OBSERVED", "BALSAM-SELECTED")
    check(digest(path()) == table("balsam_observed")[0]["sha"])
    with np.load(path()) as f:
        d = dict(f)
    return d


def scan():
    check_seals("BALSAM-SELECTED")
    items = menu()
    picks = table("balsam_picks")
    v, t, _ = families()
    r = predictions("archive", "test")
    before = r["votes"]
    training = data("archive", "dev")
    query = data("archive", "test")
    source = interventions(query)
    n = len(before)
    train = tuple(x[:, 1:] for x in matrices(training, "previous"))
    y = Supervision.make(dataset("dev"))
    reference = table("hibiscus_archive_test_fit")
    test = np.empty((n, 4, len(MODES), len(v)), "u1")
    test[:, :, 3] = before[:, :, t]
    primary = int(picks[0]["index"])
    saved = {}
    for j, (i, (tag, z, meta)) in enumerate(
        zip(v, predict(train, y, source, "previous"), strict=True)
    ):
        check(items[i] == tag and all(reference[i][k] == str(w) for k, w in meta.items()))
        a = z.reshape(3, n, 4, 3).transpose(1, 2, 0, 3)
        check(np.isfinite(a).all() and np.array_equal(a[:, :2], np.repeat(a[:, :2, :1], 3, axis=2)))
        check(np.array_equal(a[:, :3, 0], a[:, :3, 2]))
        test[:, :, :3, j] = a.argmax(-1)
        if j == primary:
            saved["history"] = a.copy()
    check(np.array_equal(test[:, :, 0], before[:, :, v]))
    train = tuple(x[:, 1:] for x in matrices(training, "current"))
    for j, (i, (tag, z, meta)) in enumerate(
        zip(t, predict(train, y, matrices(query, "current"), "current"), strict=True)
    ):
        check(items[i] == tag and all(reference[i][k] == str(w) for k, w in meta.items()))
        check(np.array_equal(z.argmax(-1), test[:, :, 3, j]))
        if j == primary:
            saved["paired"] = z
    z = np.concatenate([saved["history"], saved["paired"][:, :, None]], axis=2)
    check(np.array_equal(z.argmax(-1), test[:, :, :, primary]))
    return dict(votes=test, z=z), count_views(query["words"])


def execute(act):
    check(act in ("pick", "export", "verify"))
    check_seals(
        "BALSAM-PLAN",
        "BALSAM-CORE",
        "BALSAM-FIT-CODE",
        "HIBISCUS-FIT-CODE",
        "HIBISCUS-ARCHIVE-DEV-VOTES",
        "HIBISCUS-ARCHIVE-TEST-VOTES",
    )
    picked = selection()
    if act == "pick":
        write("balsam_picks", picked)
    check(table("balsam_picks") == [{k: str(v) for k, v in x.items()} for x in picked])
    if act == "pick":
        print(picked[0], flush=True)
        return
    if act == "verify":
        check_seals("BALSAM-OBSERVED")
    f = path()
    check(act == "export" or f.exists())
    observations, detail = scan()
    code = save(f, observations)
    records = [dict(requests=len(observations["votes"]), families=87, modes=len(MODES), sha=code)]
    for name, rows in (("observed", records), ("inputs", detail)):
        if act == "export":
            write("balsam_" + name, rows)
        check(table("balsam_" + name) == [{k: str(v) for k, v in x.items()} for x in rows])
    print(act, code, flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
