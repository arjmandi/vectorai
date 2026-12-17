"""Live, measured request service. Only unmarked data enter this module."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .defer import Policy, Purchased, acquire, fixed, resolve
from .fable_encoder import PROMPT
from .guten import check, nested
from .guten_delivery import deliver, verify
from .guten_encoder import encode
from .guten_features import feature_rows
from .guten_inspect import divide
from .guten_joint import evaluate
from .guten_service import FIELDS, Reply, serve, signature
from .guten_session import blank, gather, portions, prior

OLD = ("bounded", "choose", "read8", "prior3", "prior6")
FIXED = tuple(fixed(k) for k in range(7))


class QueryEngine:
    def __init__(self, net):
        self.net = net
        self.prefix = self.ids([PROMPT])[0]

    def ids(self, texts):
        return [v.ids for v in self.net.t.encode_batch(list(texts), add_special_tokens=False)]

    def __call__(self, x, types):
        return self.net.predict(x.astype("i4"), types.astype("i4"))[:, None, :]


@dataclass
class Proof:
    models: object
    index: object
    questions: object
    context: dict
    paid: Purchased
    rule: Policy

    def resolve(self, eager=False):
        expanded = {"reply": 0, "syntax": 0}

        def fetch(i, j, m):
            is_read = self.paid.seen[i, j]
            values = [None] * len(i)
            for tag, expense in (("reply", is_read), ("syntax", ~is_read)):
                if not expense.any():
                    continue
                batch = portions(
                    self.models,
                    self.index.library,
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

    def audit(self, view):
        all_terms, fees = self.resolve(True)
        check(
            np.array_equal(all_terms.starts, view["starts"])
            and np.array_equal(all_terms.gains, view["gain"])
        )
        check(
            fees["reply"] == self.paid.seen.sum()
            and fees["reply"] + fees["syntax"] == self.paid.turns.size
        )
        return len(self.questions)


def schedule(policies):
    choices = [*policies, *FIXED, *OLD]
    k = [item.name if isinstance(item, Policy) else item for item in choices]
    check(len(set(k)) == len(k) == 15)
    return dict(zip(k, choices, strict=True))


def lazy(rule, c, index, questions):
    start = clock()
    query, enc = encode(c.question, questions, request=True)
    t1 = clock()
    plan = index.initial(questions, query)
    t2 = clock()
    s = prior(c.models, plan)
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
            c.reader, index.shelf, [questions[r] for r in i], plan["ids"][i, j, None], "reader"
        )
        logs.append(info)
        check(info["pairs"] == len(i))
        spending[i, j] = result["reader_work"][:, 0]
        for k, array in details.items():
            array[i, j] = result[k.removeprefix("reply_")][:, 0]
        cut = clock()
        model_time += cut - read
        data = gather(feature_rows(context, "read"), i, j)
        value = c.models.location("read", data)["blend"][:, 0]
        rank_time += clock() - cut
        return value

    used = acquire(rule, s, fetch)
    t3 = clock()
    proof = Proof(c.models, index, questions, context, used, rule)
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


def method(item, c, index, questions):
    if isinstance(item, Policy):
        return lazy(item, c, index, questions)
    check(item in OLD)
    result = serve(item, c, index, questions)
    a = result.inputs
    check("expanded" not in a)
    a["expanded"] = (
        np.ones_like(a["history"]) if item.startswith("prior") else (a["history"] > 0).astype("i2")
    )
    result.stats.update(
        rank=None,
        issue=None,
        resolve=None,
        reply=result.stats["pairs"],
        syntax=int(a["expanded"].sum() - result.stats["pairs"]),
        waves=None,
    )
    return result


def compare(results, variable):
    k0 = results["bounded"]
    check(all(np.array_equal(k0.inputs["ids"], r.inputs["ids"]) for r in results.values()))
    out = []
    for rule in variable:
        r = results[rule.name]
        n = r.proof.audit(r.inputs)
        out.append(dict(method=rule.name, verified=n))
    for k in (3, 6):
        other = results["prior" + str(k)]
        ours = results["fixed" + str(k)]
        for t in ("starts", "gain", "work", "history", "ids"):
            check(np.array_equal(ours.inputs[t], other.inputs[t]), t)
        check(ours.stats["output"] == other.stats["output"])
        out.append(dict(method="fixed" + str(k), verified=len(ours.inputs["starts"])))
    v = results["choose"].proof.audit(k0.proof)
    return out, v
