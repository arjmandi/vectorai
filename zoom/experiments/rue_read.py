"""Recover the actual paid first proposals and all eight alternative addresses."""

import csv
import sys
from hashlib import sha256

import numpy as np

from src.data import CACHE, RESULTS
from src.guten import check
from src.queue_receipts import verify
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import score, write
from .recovery_panels import RANGES, read, workload

HOME = CACHE / "rue"


def table(stem):
    with (RESULTS / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def stamp(rows):
    h = sha256()
    for r in rows:
        a = r.encode("utf8")
        h.update(len(a).to_bytes(8, "little"))
        h.update(a)
    return h.hexdigest()


def read_panel(name, data):
    folder = CACHE / "queue_timed" / name
    services = table("queue_timed_" + name + "_services")
    archive = [r for r in table("queue_timed_articles") if r["panel"] == name and r["rep"] == "1"]
    selection = np.load(folder / "selection.npy")
    n = 10000
    check(np.array_equal(selection, workload(data)[:n]))
    ii = np.arange(n)
    prompt = stamp(data.queries[i] for i in selection)
    record = {}
    for how in ("queue", "eight"):
        (bill,) = [r for r in services if r["method"] == how and r["rep"] == "1"]
        file = folder / (how + "-1.npz")
        check(digest(file) == bill["sha"] and bill["prompt_sha"] == prompt)
        with np.load(file) as h:
            v = dict(h)
        verify(how, v, bill)
        check(stamp(data.docs[a][b:c] for a, b, c in v["response"][:, :3]) == bill["reply_sha"])
        record[how] = v
    raw = record["eight"]
    initial = record["queue"]
    ids = initial["ids"]
    check(np.array_equal(ids, raw["ids"]) and np.array_equal(raw["question"], initial["question"]))
    pos = initial["stop"]
    check((pos >= 0).all() and (pos < 8).all())
    token = CACHE / ("recovery_live_" + name + "_index_single") / "tokens.npz"
    (receipt,) = table("beacon_" + name)
    check(digest(token) == receipt["token_sha"])
    with np.load(token) as h:
        ptr = h["ptr"]
        slots = h["spans"]
    addr = ids[ii, pos]
    loc = initial["quoted"][:, :2]
    check((loc == np.rint(loc)).all())
    a, b = loc.astype("i8").T
    check(((0 <= a) & (a < b) & (b <= np.diff(ptr)[addr])).all())
    proposal = np.column_stack([addr, slots[ptr[addr] + a, 0], slots[ptr[addr] + b - 1, 1]])
    no = initial["code"] % 2 == 0
    check(np.array_equal(proposal[no], initial["response"][no, :3]))
    paths = np.concatenate((ids[:, :, None], raw["paid"][:, :, :2].astype("i8")), axis=2)
    check(np.array_equal(paths[ii, raw["code"] // 2], raw["response"][:, :3]))
    cost = raw["paid"][:, :, 6].astype("i8")
    check(np.array_equal(cost, np.minimum(np.diff(ptr)[ids] + raw["question"][:, None] + 3, 384)))
    choices = np.concatenate(
        (
            proposal[:, None, :],
            paths,
            raw["response"][:, None, :3],
            initial["response"][:, None, :3],
        ),
        axis=1,
    )
    grade = np.empty((n, 11), "d")
    exact = np.empty((n, 11), "i")
    for j, k in enumerate(selection):
        cache = {}
        for h, (p, left, right) in enumerate(choices[j]):
            doc = data.docs[p]
            check(0 <= left < right <= len(doc))
            answer = doc[left:right].strip()
            check(answer)
            if answer not in cache:
                cache[answer] = score(answer, data.refs[k])
            exact[j, h], grade[j, h] = cache[answer]
    answer = data.labels[selection]
    source = choices[:, :, 0] == answer[:, None]
    gold = ids == answer[:, None]
    late = gold[:, 3:].any(1)
    hard = np.take_along_axis(gold, initial["order"], axis=1)[:, 3:].any(1)
    article = data.cluster[selection]
    groups = []
    for j, label in enumerate(np.unique(article)):
        keep = article == label
        rows = []
        for column, how in [(0, "proposal"), (9, "eight"), (10, "queue")]:
            row = dict(
                panel=name,
                article=j,
                method=how,
                n=int(keep.sum()),
                n_late=int((keep & late).sum()),
                n_hard=int((keep & hard).sum()),
                exact=int(exact[keep, column].sum()),
                f1=float(grade[keep, column].sum()),
                source=int(source[keep, column].sum()),
                late=float(grade[keep & late, column].sum()),
                hard=float(grade[keep & hard, column].sum()),
            )
            if how != "proposal":
                (old,) = [t for t in archive if t["method"] == how and int(t["article"]) == j]
                check(
                    all(
                        str(x) == old[k]
                        if k in ("panel", "method")
                        else abs(float(old[k]) - x) < 1e-8
                        for k, x in row.items()
                    )
                )
            rows.append(row)
        groups.extend(rows)
    file = HOME / (name + ".npz")
    sha = save(file, dict(f1=grade[:, :10], source=source[:, :10], late=late, hard=hard, cost=cost))
    stats = dict(
        panel=name,
        n=n,
        articles=len(groups) // 3,
        prompts=prompt,
        initial=int(no.sum()),
        late=int(late.sum()),
        hard=int(hard.sum()),
        positions=int(cost.sum()),
        sha=sha,
    )
    print(
        name,
        len(groups),
        round(float(grade[:, 0].mean()), 5),
        round(float(grade[:, 9].mean()), 5),
        flush=True,
    )
    return groups, stats


def main(mode):
    check(mode in ("export", "verify"))
    check_seals(
        "RUE-PLAN",
        "RUE-INPUT-CODE",
        "BEACON-PANEL",
        "QUEUE-LIVE-DELIVERIES",
        "QUEUE-LIVE-GRADES",
        "QUEUE-LIVE-REPORT",
    )
    HOME.mkdir(exist_ok=True)
    rows = []
    meta = []
    for k, data in read():
        grades, t = read_panel(k, data)
        rows.extend(grades)
        meta.append(t)
    check(tuple(t["panel"] for t in meta) == tuple(RANGES))
    for k, v in (("articles", rows), ("receipts", meta)):
        if mode == "export":
            write("rue_" + k, v)
        check(table("rue_" + k) == [{j: str(x) for j, x in r.items()} for r in v])
    print("verified", mode, len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
