"""A common measured service for alternative proposal functions, including sparse-only search."""

from time import perf_counter as clock

import numpy as np

from .defer import acquire
from .defer_service import Proof
from .guten import check, nested
from .guten_delivery import deliver, verify
from .guten_joint import evaluate
from .guten_service import FIELDS, Reply, signature
from .guten_session import blank, gather
from .sparse_model import observations
from .sparse_rank import rank


def lexical(rule, reader, models, index, questions):
    check(not index.vectors)
    mode = models.mode

    def search():
        return rank(index.shelf, index.library[1], questions, mode)

    def locate(phase, plan, i=None, j=None):
        data = observations(plan, mode, phase)
        if i is not None:
            data = gather(data, i, j)
        return models.location(phase, data)

    return serve(rule, reader, models, index, questions, search, locate)


def serve(rule, reader, models, index, questions, search, location, encoder=None):
    """Call search on this request. All expensive observations are initiated from fetch."""
    start = clock()
    if encoder is None:
        t1 = start
        enc = {"pieces": 0, "padded": 0}
        plan = search()
    else:
        query, enc = encoder(questions)
        t1 = clock()
        plan = search(query)
    t2 = clock()
    s = location("initial", plan)
    details = blank(plan)
    context = plan | details
    spending = np.zeros((*s.shape, 2), "i4")
    logs = []
    model_time = 0.0
    rank_time = clock() - t2

    def fetch(i, j):
        nonlocal model_time, rank_time
        read = clock()
        check(not spending[i, j].any())
        result, info = evaluate(
            reader, index.shelf, [questions[r] for r in i], plan["ids"][i, j, None], "reader"
        )
        logs.append(info)
        check(info["pairs"] == len(i))
        spending[i, j] = result["reader_work"][:, 0]
        for k, array in details.items():
            array[i, j] = result[k.removeprefix("reply_")][:, 0]
        cut = clock()
        model_time += cut - read
        value = location("read", context, i, j)[:, 0]
        rank_time += clock() - cut
        return value

    used = acquire(rule, s, fetch)
    t3 = clock()
    proof = Proof(models, index, questions, context, used, rule)
    answer, expansions = proof.resolve()
    x = answer.starts
    t4 = clock()
    payload = deliver(index.shelf, x)
    t5 = clock()

    # Numerical checks and output hashes are outside the measured response.
    lengths = verify(index.shelf, x, payload)
    check(nested(x, index.shelf.n).all())
    check(np.array_equal((spending > 0), np.repeat(used.seen[:, :, None], 2, axis=2)))
    calls = {k: sum(r[k] for r in logs) for k in FIELDS}
    calls["joint"] = calls.pop("seconds")
    check(calls["pairs"] == used.seen.sum() and calls["calls"] == spending[:, :, 1].sum())
    check(calls["tokens"] == spending[:, :, 0].sum() and calls["tokens"] <= calls["padded"])
    check(len(logs) == int(used.turns.max()) and model_time >= calls["joint"])
    stats = dict(
        method=rule.name,
        questions=len(questions),
        seconds=t5 - start,
        encode=t1 - start,
        search=t2 - t1,
        read=t4 - t2,
        format=t5 - t4,
        question_tokens=enc["pieces"],
        question_padded=enc["padded"],
        rounds=len(logs),
        compute=rank_time,
        decide=t3 - t2 - rank_time - model_time,
        solves=int(answer.steps.sum()),
        **calls,
        output=signature(payload),
        **lengths,
        rank=rank_time,
        issue=model_time,
        resolve=t4 - t3,
        reply=expansions["reply"],
        syntax=expansions["syntax"],
        waves=int(answer.turns.max()),
    )
    check(stats["decide"] >= 0 and stats["seconds"] > 0)
    return Reply(
        stats,
        dict(
            starts=x,
            gain=answer.gains,
            history=used.turns,
            work=spending,
            ids=plan["ids"].astype("i4"),
            expanded=answer.turns,
        ),
        proof,
    )
