"""Independent checks for fresh deliveries. Replay needs only aggregate files."""

import json
import sys

import numpy as np

from src.queue_swap import (
    ARMS,
    CACHE,
    CORE,
    GAPS,
    ORIGINAL,
    OUT,
    PANELS,
    REFERENCE,
    REPS,
    ROOT,
    check,
    emit,
    pins,
    read,
    recipe,
    sha,
)
from src.queue_swap_stats import TAGS, clocks, report

LOCKS = (
    "QUEUE-SWAP-PLAN",
    "QUEUE-SWAP-CODE",
    "QUEUE-SWAP-PARITY",
    "QUEUE-SWAP-SERVICE",
    "QUEUE-SWAP-GRADE",
)
FILE = OUT / "queue_swap_articles.npz"
TABLES = ("indices", "services", "waves")


def check_gap(name, v):
    # Reconstruct the entire prefix and its selected answer independently.
    score = v["gap_score"]
    prior = v["gap_prior"]
    n = len(prior)
    check(
        prior.shape == score.shape == (n, 8)
        and np.isfinite(score).all()
        and np.isfinite(prior).all()
    )
    if name == "adaptive_prior":
        check(np.array_equal(score, prior))
    else:
        check(name == "adaptive_cosine" and np.abs(score).max() < 1.00001)
    pos = np.array([sorted(range(8), key=lambda j: -x[j]) for x in score])
    w = np.take_along_axis(score, pos, axis=1)
    count = 1 + (w[:, :-1] - w[:, 1:]).argmax(1)
    check(np.array_equal(v["gap_count"], count))
    q, k = np.nonzero(np.arange(8)[None, :] < count[:, None])
    j = pos[q, k]
    tr = np.zeros(n, "u4")
    np.bitwise_or.at(tr, q, (j.astype("u4") + 1) << (4 * k.astype("u4")))
    check(np.array_equal(tr, v["trace"]) and np.array_equal(tr, v["allowed"]))
    p = v["paid"][q, j].astype(float)
    marks = np.full((n, 8), -np.inf)
    marks[q, j] = prior[q, j] + 1.5 * (p[:, 2] - 0.5 * p[:, 3])
    check(np.isfinite(p).all() and np.array_equal(2 * marks.argmax(1) + 1, v["code"]))
    return count


def receipt(job, rep, b, steps, base, prompt, n, docs, expected_mix):
    from src import queue_receipts as audit

    from .queue_live_run import fingerprint, text_fingerprint

    name = b["method"]
    file = CACHE / (job + "_" + str(rep)) / (name + ".npz")
    check(b["sha"] == sha(file) and b["prompt_sha"] == prompt)
    with np.load(file, allow_pickle=False) as z:
        v = dict(z)
    plan = recipe(name)
    for k in ("ids", "order", "response", "trace", "allowed", "code", "question"):
        check(fingerprint(v[k]) == b[k + "_sha"])
    check((v["ids"] < len(docs)).all() and v["ids"].shape == (n, 8))
    for k in ("ids", "question", "order"):
        if k != "order" or plan.service != "eight":
            check(np.array_equal(base.setdefault(k, v[k]), v[k]), k)
    audit.verify(plan.service, v, b)
    if name in GAPS:
        check_gap(name, v)
        check(np.array_equal(base.setdefault("prior", v["gap_prior"]), v["gap_prior"]))
    else:
        audit.validate_steps(plan.service, b, steps)
    t = v["response"]
    if name == "mixture":
        check(np.array_equal(t[:, 3], expected_mix))
    if name == REFERENCE:
        check(np.all(t[:, 3] == 8) and np.isfinite(v["paid"]).all())
    if plan.service == "earlier":
        from src.trail import history

        paid = v["code"] % 2 == 1
        check(np.all((history(v["trace"])[paid] == t[paid, 5, None]).any(axis=1)))
    else:
        # Independent check on token prices for every purchased query-document row.
        paid = np.isfinite(v["paid"][:, :, 0])
        known = base.setdefault("cost", np.zeros((n, 8), int))
        tags = v["paid"][:, :, 6]
        check(np.all((known[paid] == 0) | (known[paid] == tags[paid])))
        known[paid] = tags[paid]
    words = []
    for d, start, stop in t[:, :3]:
        page = docs[d]
        check(0 <= start < stop <= len(page))
        x = page[start:stop]
        check(x and x.strip() == x)
        words.append(x)
    check(b["reply_sha"] == text_fingerprint(words))
    return v, words


def archive(job):
    from src import queue_receipts as audit

    from .queue_live_run import HOME, files, key
    from .reader_replay import records

    if job == "pilot":
        # Old rehearsal used only 256 documents. No response comparison is valid.
        return {}
    saved = {}
    for b in records(files(job)[1]):
        name, rep = b["method"], int(b["rep"])
        file = HOME / job / (key(name, rep) + ".npz")
        check(sha(file) == b["sha"] and (name, rep) not in saved)
        with np.load(file, allow_pickle=False) as d:
            raw = dict(d)
        audit.verify(name, raw, b)
        saved[name, rep] = raw
    check(set(name for name, rep in saved) == set(ORIGINAL))
    return saved


def movements(job, rep, saved, old, first):
    from src.queue_receipts import paired

    rows = []

    def pair(method, base, tag, v):
        x = saved[method][0]
        check(np.array_equal(v["ids"], x["ids"]) and np.array_equal(v["question"], x["question"]))
        loc = int((v["order"] != x["order"]).any(1).sum())
        rows.append(
            dict(
                panel=job,
                repeat=rep,
                method=method,
                comparison=tag,
                base=base,
                different_order=loc,
                **paired(v, x),
            )
        )

    for name in ARMS:
        if name != CORE:
            pair(name, CORE, "same_pass", saved[CORE][0])
        if name not in (CORE, REFERENCE):
            pair(name, REFERENCE, "same_pass", saved[REFERENCE][0])
        if first:
            pair(name, name, "repeat", first[name][0])
        if old and name in ORIGINAL:
            r = rep if (name, rep) in old else 1
            pair(name, name, "historical_" + str(r), old[name, r])
        if name in (
            "radius_step",
            "radius_independent",
            "radius_selective",
            "radius_fixed",
            "site_fixed",
            "site_independent",
        ):
            base = recipe(name).service
            if base != CORE:
                pair(name, base, "spatial", saved[base][0])
    return rows


def judge(data, selection, saved):
    from src.queue_receipts import articles

    from .common import score

    origin = saved[CORE][0]
    baseline = saved[REFERENCE][0]["response"]
    references = data.labels[selection]
    gold = origin["ids"] == references[:, None]
    cluster = data.cluster[selection]
    out = []
    for method in ARMS:
        v, words = saved[method]
        em, f1 = np.array(
            [score(reply, data.refs[i]) for i, reply in zip(selection, words, strict=True)]
        ).T
        a = articles(cluster, v["response"], baseline, references, em, f1, gold, origin["order"])
        check([t["article"] for t in a] == list(range(len(np.unique(cluster)))))
        out.append([[t[k] for k in TAGS] for t in a])
    return np.array(out, float)


def one(job, reps):
    from src.queue_budget import DEPTH, SEED, assignment

    from .queue_live_run import HOME, JOBS, text_fingerprint, workload_inputs
    from .reader_replay import records
    from .recovery_live import panel
    from .recovery_panels import workload

    data = panel(job)
    docs, warm, questions, selection = workload_inputs(job)
    n = len(selection)
    check(data.docs == docs and np.array_equal(selection, workload(data)[:n]))
    check(
        len(set(warm + questions)) == n + 16 and questions == [data.queries[j] for j in selection]
    )
    check(np.array_equal(selection, np.load(HOME / job / "selection.npy")))
    prompt = text_fingerprint(questions)
    shares = {
        r["method"]: float(r["share"]) for r in records("conduit_shares") if r["panel"] == "pooled"
    }
    expected_mix = DEPTH[assignment(n, shares, SEED + JOBS.index(job))]
    base = {}
    deliveries = {}
    for rep in reps:
        packet = json.loads((CACHE / (job + "_" + str(rep)) / "output.json").read_bytes())
        indices, services, waves = (packet[k] for k in TABLES)
        clocks(job, rep, indices, services, waves)
        check(all(int(a["docs"]) == len(docs) for a in indices))
        saved = {}
        for b in services:
            steps = [w for w in waves if w["method"] == b["method"]]
            saved[b["method"]] = receipt(job, rep, b, steps, base, prompt, n, docs, expected_mix)
        check(set(saved) == set(ARMS) and (base["cost"] > 0).all())
        deliveries[rep] = saved
    old = archive(job)
    changes = []
    for rep, saved in deliveries.items():
        changes.extend(movements(job, rep, saved, old, deliveries[1] if rep > 1 else {}))
    # Read labels only after authentication, coordinate checking and paired movement.
    stacks = np.stack([judge(data, selection, deliveries[rep]) for rep in reps])
    print("verified", job, stacks.shape, len(changes), flush=True)
    return stacks, changes


def inventory():
    """Bytes of shared artifacts loaded, including policy inputs and tokenizer files."""
    from .overtake_select import law
    from .queue_live_run import fingerprint

    items = []

    def add(group, path):
        p = ROOT / path
        check(p.is_file() and p.stat().st_size > 0, str(path))
        items.append(dict(component=group, relative=path, bytes=p.stat().st_size, sha=sha(p)))

    for k, t in (("reader", "vocab.txt"), ("bge", "tokenizer.json")):
        for f in ("model.safetensors", "config.json", t):
            add("shared", "tmp/" + k + "/" + f)
    for k in ("pointer_main.json", "aperture-main.safetensors"):
        add("locator", "output/" + k)
    for k in ("recovery-live.json", "recovery/need.cbm"):
        add("earlier", "output/" + k)
    for k in ("gather", "junction-exchange", "feather-equilibrium", "feather-step"):
        add(k, "output/" + k + ".safetensors")
    for root, views, targets in (
        ("gather", ("single", "box", "field"), ("source", "shortfall", "paid")),
        ("rescue", ("single", "field"), ("source", "paid")),
        ("conduit", ("span", "simple"), ("gain", "harm", "short")),
        ("dividend", ("main", "equilibrium", "step"), ("gain", "harm", "short")),
    ):
        add("metadata", "tmp/" + root + "/models.json")
        for a in views:
            for t in targets:
                add(root + "_" + a, "tmp/" + root + "/" + a + "-" + t + ".cbm")
    for k in ("dividend", "rescue"):
        add(k, "output/" + k + "-settings.json")
    add("mixture", "results/conduit_shares.csv")
    samples = law()
    check(sum(map(len, samples)) == 3072 * 8)
    for t, arr in zip(("true", "false"), samples, strict=True):
        check(arr.dtype == np.float64 and arr.ndim == 1 and np.isfinite(arr).all())
        items.append(
            dict(
                component="empirical", relative="tune_" + t, bytes=arr.nbytes, sha=fingerprint(arr)
            )
        )
    check(len(set(i["relative"] for i in items)) == len(items))
    return items


def pilot(mode):
    pins(*LOCKS)
    a, events = one("pilot", [1])
    raw = json.loads((CACHE / "pilot_1" / "output.json").read_bytes())
    summary = []
    for b in raw["services"]:
        name = b["method"]
        data = a[0, ARMS.index(name)].sum(axis=0)
        row = dict(zip(TAGS, data, strict=True))
        check(row["n"] == 48 and row["reads"] == b["calls"] and row["cost"] == b["tokens"])
        summary.append(
            dict(
                method=name,
                **row,
                setup=b["setup"],
                outer=b["outer"],
                total=b["total"],
                waves=b["waves"],
                proposals=b["proposals"],
                reply_sha=b["reply_sha"],
            )
        )
    emit("pilot", summary, mode)
    emit("pilot_changes", events, mode)
    items = inventory()
    emit("weights", items, mode)
    print("inventory", len(items), sum(t["bytes"] for t in items))


def delivery(mode):
    pins(*LOCKS, "QUEUE-SWAP-PILOT", "QUEUE-SWAP-LIVE", "QUEUE-LIVE-DELIVERIES")
    emit("weights", inventory(), "verify")
    arrays = {}
    movement = []
    for job in PANELS:
        a, log = one(job, REPS)
        arrays[job] = a
        movement.extend(log)
    if mode == "export" and not FILE.exists():
        p = FILE.with_suffix(".pending.npz")
        np.savez_compressed(p, **arrays)
        p.replace(FILE)
    with np.load(FILE, allow_pickle=False) as d:
        check(set(d) == set(arrays))
        for job, a in arrays.items():
            check(np.array_equal(a, d[job]))
    emit("changes", movement, mode)
    print(mode, "delivery", len(movement), sha(FILE))


def totals(mode):
    pins(*LOCKS, "QUEUE-SWAP-PILOT", "QUEUE-SWAP-LIVE", "QUEUE-SWAP-SCORED")
    if mode != "export":
        pins("QUEUE-SWAP-RESULTS")
    tables = {k: read(k) for k in TABLES}
    with np.load(FILE, allow_pickle=False) as f:
        out = report(tables, dict(f))
    for k, rows in out.items():
        emit(k, rows, mode)
        print(mode, k, len(rows))


def run(job, mode):
    check(
        job in ("pilot", "delivery", "totals")
        and (mode in ("export", "verify") or (job == "totals" and mode == "replay"))
    )
    {"pilot": pilot, "delivery": delivery, "totals": totals}[job](mode)


if __name__ == "__main__":
    run(*sys.argv[1:])
