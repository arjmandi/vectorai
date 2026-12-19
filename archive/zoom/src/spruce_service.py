"""Equivalent service interfaces for controlled host replay and fresh neural work."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .defer import acquire, resolve
from .defer_service import Proof
from .guten import check, nested
from .guten_bank import assemble
from .guten_delivery import deliver, verify
from .guten_inspect import divide
from .guten_joint import evaluate
from .guten_service import FIELDS, Reply, signature
from .guten_session import blank, gather
from .pool import query
from .pool_model import observations
from .spruce_clauses import describe
from .spruce_rank import initial, lexical


def batch_phrases(models, library, questions, data, i, j, kind):
    value = describe(*library, questions, data, i, j, kind)
    score = models.extent(kind, value)
    return assemble((len(i), 1), value, score)


@dataclass
class Quick(Proof):
    search: object

    def resolve(self, eager=False):
        expanded = {"reply": 0, "syntax": 0}

        def fetch(i, j, m):
            is_read = self.paid.seen[i, j]
            values = [None] * len(i)
            for tag, expense in (("reply", is_read), ("syntax", ~is_read)):
                if not expense.any():
                    continue
                batch = batch_phrases(
                    self.models,
                    (self.index.library[0], self.search),
                    self.questions,
                    self.context,
                    i[expense],
                    j[expense],
                    tag,
                )
                expanded[tag] += int(expense.sum())
                for k, s, q in zip(
                    np.flatnonzero(expense), batch["extent"][:, 0], batch["mass"][:, 0], strict=True
                ):
                    values[k] = divide(s, q, m[k])
            return values

        display = resolve(
            self.context["left"],
            self.context["right"],
            self.index.shelf.n,
            self.paid.score,
            fetch,
            eager=eager,
        )
        check(sum(expanded.values()) == (display.turns > 0).sum())
        return display, expanded


@dataclass
class Live:
    engine: object
    reader: object
    shelf: object
    questions: object

    def encode(self, questions):
        check(questions is self.questions)
        return query(self.engine, questions)

    def read(self, i, j, plan):
        return evaluate(
            self.reader,
            self.shelf,
            [self.questions[r] for r in i],
            plan["ids"][i, j, None],
            "reader",
        )


def serve(rule, source, models, index, questions, fast):
    start = clock()
    q, enc = source.encode(questions)
    t1 = clock()
    if fast:
        search = lexical(index.shelf, index.library[1], questions)
        plan = initial(index.shelf, search.terms, index.vectors, q)
    else:
        plan = index.initial(questions, q)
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

    used = acquire(rule, s, fetch)
    t3 = clock()
    args = (models, index, questions, context, used, rule)
    proof = Quick(*args, search) if fast else Proof(*args)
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
