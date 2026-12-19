"""Balanced interventions on the same passages. One fresh prompt per mask."""

from dataclasses import dataclass
from random import Random

from .finish_contract import build
from .turns import formatted, passage

COUNT = 16
SEED = 98243


def job(phase):
    if phase not in ("pilot", "test"):
        raise ValueError("Check phase")
    return "cube-" + phase


def pick(addresses, response):
    if not all(addresses):
        return "absent", ()
    if response is None or not response.strip():
        return "unanswered", ()
    if len(addresses) != 4 or any(len(a) != 1 for a in addresses):
        return "ambiguous", ()
    loc = tuple(sorted(x[0] for x in addresses))
    if len(set(loc)) != 4:
        return "coincident", ()
    return "admit", loc


@dataclass(frozen=True)
class Case:
    book: int
    index: int
    name: str
    question: str
    positions: tuple
    docs: tuple

    def __post_init__(self):
        if (
            not 0 <= self.index < 100000
            or self.book < 0
            or len(self.positions) != 4
            or self.positions != tuple(sorted(set(self.positions)))
            or self.positions[0] < 0
            or len(self.docs) != 4
            or not all(doc.strip() for doc in self.docs)
        ):
            raise ValueError("Check independent source coordinates")

    @property
    def key(self):
        return self.book * 100000 + self.index

    def request(self, mask):
        if type(mask) is not int or not 0 <= mask < COUNT:
            raise ValueError("Bad set")
        body = "".join(
            passage(i, text)
            for k, (i, text) in enumerate(zip(self.positions, self.docs, strict=True))
            if mask & (1 << k)
        )
        return build(self.name, self.question, body)


def schedule(cases):
    rng = Random(SEED)
    ids = list(cases)
    if not ids or len({c.key for c in ids}) != len(ids):
        raise ValueError("Missing or repeated question")
    rng.shuffle(ids)
    for i, case in enumerate(ids):
        j = i % COUNT
        if not j:
            masks = rng.sample(range(COUNT), COUNT)
        yield case, tuple(masks[j:] + masks[:j])


def prepare(cases, count):
    jobs, receipts = [], []
    for case, order in schedule(cases):
        calls = []
        for slot, mask in enumerate(order):
            user, digest = case.request(mask)
            n = count(formatted(user))
            if not 0 < n <= 16384:
                raise ValueError("Check untruncated length before issuing")
            calls.append(dict(role=str(mask), users=[user], lengths=[[n, 0]]))
            receipts.append(
                dict(
                    item=case.key,
                    book=case.book,
                    index=case.index,
                    group=len(jobs),
                    slot=slot,
                    mask=mask,
                    size=mask.bit_count(),
                    prompt=digest,
                    tokens=n,
                )
            )
        jobs.append(dict(item=case.key, turns=calls))
    if len({r["prompt"] for r in receipts}) != len(receipts):
        raise ValueError("A prompt appears more than once")
    return jobs, receipts
