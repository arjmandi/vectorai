"""Reopen each receipt, check the literal source words, then aggregate by article."""

import json
import sys
from itertools import combinations

import numpy as np

from src import queue_receipts as audit
from src.beacon import require
from src.beacon_field import SIZE
from src.beacon_record import PANELS, digest
from src.conduit_policy import CURRENT, MAIN
from src.data import CACHE
from src.queue_budget import DEPTH, SEED, assignment
from src.rank_forecast import opening
from src.velocity_store import check_seals

from .beacon_grade import predictions, single
from .common import score, write
from .conduit_data import observations
from .conduit_service import path
from .feather_grade import points
from .feather_quotes import locate_archive
from .queue_live_run import HOME, JOBS, files, fingerprint, key, select, text_fingerprint
from .reader_replay import records
from .recovery_live import panel
from .recovery_panels import workload


def old(job, positions):
    y, rows, ids, ptr, slots = locate_archive(job)
    source = single(job)
    require(
        source["token_sha"] == digest(CACHE / f"recovery_live_{job}_index_single" / "tokens.npz")
        and np.array_equal(positions, rows),
        "Wrong reference tokens",
    )
    raw = predictions(job, source, y)
    receipt = next(r for r in records("conduit_service") if r["panel"] == job)
    require(digest(path(job)) == receipt["action_sha"], "Changed historic allocation")
    obs = observations(job, y)
    quoted = points(ids, ptr, slots, obs.packet, obs.pointer)
    with np.load(path(job)) as data:
        k = CURRENT.index(MAIN)
        code, mask, trace = (data[key][k] for key in ("code", "mask", "trace"))
    j = code // 2
    i = np.arange(len(ids))
    paid = audit.readset(trace)
    lohi = np.where((code % 2 == 1)[:, None], raw[i, j, :2], quoted[:, 1:])
    response = np.column_stack(
        (ids[i, j], lohi, SIZE[mask], (raw[:, :, 6] * paid).sum(1), j)
    ).astype("i")
    return dict(
        response=response,
        ids=ids,
        order=opening(y).astype("i1"),
        code=code,
        trace=trace,
        allowed=trace,
        stop=obs.pointer,
        quoted=obs.packet.astype("f"),
        paid=np.where(paid[:, :, None], raw, np.nan).astype("f"),
    )


def deliver(job, folder, services, data, selection, real):
    expected = text_fingerprint(data.queries[i] for i in selection)
    n = len(selection)
    require(np.array_equal(selection, workload(data)[:n]), "Different request order")
    shares = {
        r["method"]: float(r["share"]) for r in records("conduit_shares") if r["panel"] == "pooled"
    }
    saved = {}
    for bill in services:
        name, rep = bill["method"], int(bill["rep"])
        tag = key(name, rep)
        file = folder / (tag + ".npz")
        require(
            expected == bill["prompt_sha"] and digest(file) == bill["sha"],
            "Changed inputs or responses",
        )
        with np.load(file) as h:
            v = dict(h)
        for k in ("ids", "order", "response", "trace", "allowed", "code", "question"):
            require(fingerprint(v[k]) == bill[k + "_sha"], "Different record")
        audit.verify(name, v, bill)
        t = v["response"]
        if name == "mixture":
            require(
                np.array_equal(t[:, 3], DEPTH[assignment(n, shares, SEED + JOBS.index(job))]),
                "Different fixed mix",
            )
        answers = []
        for d, lft, rgt in t[:, :3]:
            page = data.docs[int(d)]
            require(0 <= lft < rgt <= len(page), "Returned coordinates are outside the source")
            answers.append(page[lft:rgt])
        require(
            text_fingerprint(answers) == bill["reply_sha"]
            and all(z == z.strip() and z for z in answers),
            "Changed words",
        )
        saved[tag] = v, answers
    old_queue = old(job, selection) if real else None
    paired = []
    for a, b in combinations(saved, 2):
        before, after = saved[a][0], saved[b][0]
        if (
            a == "queue-1"
            or b == "queue-1"
            or a.split("-")[0] == b.split("-")[0]
            or "eight-1" in (a, b)
        ):
            paired.append(dict(panel=job, first=a, second=b, **audit.paired(before, after)))
    if real:
        for name in ("queue-1", "queue-2", "length-1", "bound-1", "bound-2"):
            v = saved[name][0]
            require(
                np.array_equal(old_queue["ids"], v["ids"])
                and np.array_equal(old_queue["order"], v["order"]),
                "Different historic grouping",
            )
            paired.append(
                dict(panel=job, first="archive", second=name, **audit.paired(old_queue, v))
            )
    # Open the answer key only after every delivery and all reference comparisons are complete.
    baseline = saved["eight-1"][0]["response"]
    origin = saved["queue-1"][0]
    references = data.labels[selection]
    gold = origin["ids"] == references[:, None]
    cluster = data.cluster[selection]
    rows = []
    for bill in services:
        name, rep = bill["method"], int(bill["rep"])
        v, words = saved[key(name, rep)]
        em, f1 = np.array(
            [score(reply, data.refs[i]) for i, reply in zip(selection, words, strict=True)]
        ).T
        values = audit.articles(
            cluster, v["response"], baseline, references, em, f1, gold, origin["order"]
        )
        rows.extend(dict(panel=job, method=name, rep=rep, **r) for r in values)
    return rows, paired


def main(cpu):
    articles = []
    changes = []
    if not cpu:
        check_seals("QUEUE-LIVE-GRADE-CODE", "QUEUE-LIVE-DELIVERIES")
    for job in ("pilot",) if cpu else PANELS:
        data = panel(job)
        if cpu:
            folder = HOME / "cpu"
            indices, services, steps = [
                json.loads((folder / (s + ".json")).read_bytes()) for s in files(job)
            ]
        else:
            folder = HOME / job
            indices, services, steps = [records(s) for s in files(job)]
        selection = np.load(folder / "selection.npy")
        audit.check(job, indices, services, steps, 9 if cpu else 10000, "host" if cpu else select())
        group, both = deliver(job, folder, services, data, selection, not cpu)
        articles.extend(group)
        changes.extend(both)
        print(job, len(group), len(both), flush=True)
    if not cpu:
        write("queue_timed_articles", articles)
        write("queue_timed_paired", changes)
    else:
        audit.observations(articles, services)
        for job in PANELS:
            known = old(job, workload(panel(job))[:10000])
            require(audit.paired(known, known)["output"] == 0, "Invalid archive")
            print("archive", job, known["response"][:, 3].sum(), flush=True)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["cpu"]), "Usage: [cpu]")
    main(len(sys.argv) == 2)
