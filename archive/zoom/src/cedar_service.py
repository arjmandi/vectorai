"""Fresh service following SPRUCE with a pluggable batch planner and paid-reply audit."""

from time import perf_counter as clock

import numpy as np

from .guten import check, nested
from .guten_delivery import deliver, verify
from .guten_service import FIELDS, Reply, signature
from .guten_session import blank, gather
from .pool_model import observations
from .spruce_rank import initial, lexical
from .spruce_service import Quick


def serve(rule, source, models, index, questions, learned):
    start = clock()
    q, enc = source.encode(questions)
    t1 = clock()
    search = lexical(index.shelf, index.library[1], questions)
    plan = initial(index.shelf, search.terms, index.vectors, q)
    t2 = clock()

    def location(phase, inputs, i=None, j=None):
        data = observations(inputs, models.mode, phase)
        if i is not None:
            data = gather(data, i, j)
        return models.location(phase, data)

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
        result, info = source.read(i, j, plan)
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

    used, fallback = rule.purchase(s, fetch, learned)
    t3 = clock()
    args = (models, index, questions, context, used, rule)
    proof = Quick(*args, search)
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
        fallback=fallback,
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
            prior=s.astype("d"),
            paid=used.score,
            work=spending,
            ids=plan["ids"].astype("i4"),
            expanded=answer.turns,
        ),
        proof,
    )
