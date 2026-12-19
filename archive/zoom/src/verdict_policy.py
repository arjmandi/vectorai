"""Frozen readers served without any access to their assessment."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from .beacon import full_fees, locate, require
from .beacon_field import POWERS, PRICES, SIZE, ordered
from .beacon_record import PANELS as ORIGINAL
from .beacon_search import STATIC
from .crossing import DEPTH, MAIN
from .crossing import PANELS as EXTRA
from .fusion import Decision, live
from .fusion_grade import receipts
from .trail import Access, verify_trace
from .verdict import FAMILIES, PREMIUMS, forecast, play

PANELS = {**dict.fromkeys(ORIGINAL, 10000), **EXTRA}
COLLECTIONS = {**{p: (p,) for p in ORIGINAL}, "pooled": ORIGINAL, **{p: (p,) for p in EXTRA}}
TAGS = ("target", "guard", "mean", "diagnostic")
PRIMARY = "two_target"
MATCH = "same_two"
NEW = tuple("utility_" + k for k in DEPTH)
DYNAMIC = tuple("adaptive_" + str(i) for i in range(9))
ORDER = (
    *(f"{k}_{j}" for k in FAMILIES for j in TAGS),
    *("same_" + k for k in FAMILIES),
    MAIN,
    *DEPTH,
    *NEW,
    *DYNAMIC,
)


@dataclass(frozen=True)
class Reader:
    family: str
    u: int
    v: int
    fee: float
    fallback: bool

    @property
    def components(self):
        return FAMILIES[self.family]

    def model(self, y, law, est):
        _, _, m, p = self.components
        return forecast(y, law, self.u, self.v, m, p, est.source)


def settings(values):
    out = {}
    for t in values:
        k = t["family"]
        tag = t["tag"]
        name = k + "_" + tag
        require(
            k in FAMILIES
            and tag in TAGS
            and t["fee"] == PRICES[t["step"]]
            and (t["u"], t["v"]) in PREMIUMS
            and name not in out
            and t["fallback"] == int(not t["met"] and tag == "target"),
            "Changed selection",
        )
        out[name] = Reader(k, t["u"], t["v"], t["fee"], bool(t["fallback"]))
    require(tuple(out) == ORDER[: len(FAMILIES) * len(TAGS)], "Wrong family order")
    r = out[PRIMARY]
    if r.fallback:
        r = out["two_diagnostic"]
    for k in FAMILIES:
        out["same_" + k] = Reader(k, r.u, r.v, r.fee, False)
    return out


@dataclass(frozen=True)
class Answer:
    act: Decision
    code: np.ndarray

    def checked(self, y):
        mask = self.act.mask
        verify_trace(self.act.trace, mask)
        code = self.code
        require(
            code.shape == mask.shape == (len(y["question"]),)
            and code.dtype == np.uint8
            and np.all(code < 16)
            and np.all((code % 2 == 0) | ((mask & POWERS[code // 2]) > 0))
            and np.array_equal(
                (full_fees(y) * ((mask[:, None] & POWERS) > 0)).sum(1), self.act.billed
            ),
            "Answer has an unpaid component",
        )
        return self

    def summary(self, panel, name, seconds):
        paid = (self.act.mask & POWERS[self.code // 2]) > 0
        return dict(
            **receipts(panel, name, self.act, seconds),
            old_unread=int((~paid).sum()),
            old_paid=int((paid & (self.code % 2 == 0)).sum()),
            new=int((self.code % 2 == 1).sum()),
            answer_sha=sha256(self.code.tobytes()).hexdigest(),
        )


def earlier(est, view, charge, raw):
    """The earlier frozen rule. Only replies traversing the callback enter the scorer."""
    y = view.y
    gate = Access(raw)
    scores = np.full(y["prior"].shape, -np.inf)

    def call(i, j):
        reply = gate(i, j)
        scores[i, j] = y["prior"][i, j].astype(float) + 1.5 * (
            reply[:, 2].astype(float) - 0.5 * reply[:, 3].astype(float)
        )
        return reply

    require(charge.family == "source_time_paid" and not charge.full, "Changed reference reader")
    act = live(
        est.source,
        est.field("source", charge.late, charge.hard),
        "time",
        *charge.price(),
        call,
        lambda i, j, x: view.chance("source", "direct", i, j, x),
    )
    gate.match(act)
    code = np.where(act.mask > 0, 2 * scores.argmax(1) + 1, 2 * locate(y))
    return Answer(act, code.astype(np.uint8))


def request(y, raw, model, key, fee=0.0, count=None, rank=None, rule="utility"):
    gate = Access(raw)
    journey = play(y, model, gate, key, fee, count, rank)
    gate.match(journey.action)
    return Answer(journey.action, journey.choice(rule))


def serve(panel, y, raw, est, law, plan, view, charge):
    logs = []
    answers = {}

    def add(key, answer, start):
        duration = perf_counter() - start
        require(key not in answers, "Duplicate reader")
        logs.append(answer.summary(panel, key, duration))
        answers[key] = answer.checked(y)

    for name, r in plan.items():
        t = perf_counter()
        model = r.model(y, law, est)
        key, rule, _, _ = r.components
        if r.fallback:
            result = request(
                y, raw, model, key, count=8, rank=ordered(y, est, "retrieval"), rule="fixed"
            )
        else:
            result = request(y, raw, model, key, r.fee, rule=rule)
        add(name, result, t)
    for k in ("plain", "fixed"):
        a, b = answers["same_" + k].act, answers[MATCH].act
        require(np.array_equal(a.trace, b.trace), "Terminal comparison has different work")
    t = perf_counter()
    add(MAIN, earlier(est, view, charge, raw), t)
    model = plan[MATCH].model(y, law, est)
    for prefix, term in (("", "fixed"), ("utility_", "utility")):
        for k in STATIC:
            rank = ordered(y, est, k)
            for i in range(9):
                t = perf_counter()
                add(
                    prefix + k + "_" + str(i),
                    request(y, raw, model, "two", count=i, rank=rank, rule=term),
                    t,
                )
    for i, k in enumerate(DYNAMIC):
        t = perf_counter()
        add(k, request(y, raw, model, "two", count=i), t)
    require(tuple(answers) == ORDER and len(set(ORDER)) == len(ORDER) == 129, "Changed reader list")
    for k in (*DEPTH, *NEW, *DYNAMIC):
        require(np.all(SIZE[answers[k].act.mask] == int(k[-1])), "Changed depth")
    return answers, logs
