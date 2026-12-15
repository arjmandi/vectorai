"""A single write makes a strictly nested path and a second path with foldable sentences."""

import json

from .data import OUT
from .folding import History
from .outlines import Outline
from .overview import BUDGETS


def combine(new, old, direct, amount=0.0, mix=0.0, scale=0.0, weight=(1.0, 1.0, 1.0)):
    scores = []
    for a, b, x, w in zip(new, old, direct, weight, strict=True):
        u = (1.0 - amount) * a + amount * b
        z = u - u.mean()
        ys = max(z.std(), 1.0e-6)
        xs = max(x.std(), 1.0e-6)
        scores.append(w * ((1.0 - mix) * z + mix * x * ys / xs) * ys ** (-scale))
    return scores


class Story:
    def __init__(self):
        self.model = Outline()
        self.params = json.loads((OUT / "outline.json").read_text())

    def plan(self, texts, title, both=False):
        g, f, _ = self.model.compile(texts, title)
        v = self.model.estimate(g, f)
        old, x = self.model.original(g, f)
        strict = g.read(g.choose(combine(v, old, x, **self.params["nested"])))
        if not both:
            return strict
        p = self.params["independent"]
        single = combine(v, old, x, amount=p["amount"], mix=p["mix"])
        h = History(g.vertices, f["lens"])
        selected = h.choose(h.utility(single), 224, allowance=self.params["allowance"])
        return strict, g.read(selected.index)


def validate(record):
    if "active" not in record:
        raise ValueError("This file has no folding plan. Write it with --writer outline.")
    seen = set()
    if len(record["active"]) != 3:
        raise ValueError("Missing summary level")
    for step, ids in enumerate(record["active"]):
        if (
            any(type(x) is not int or x < 0 or x >= len(record["starts"]) for x in ids)
            or sorted(set(ids)) != ids
        ):
            raise ValueError("Invalid source addresses")
        seen.update(ids)
        if sum(len(interval(record, i).split()) for i in ids) > BUDGETS[step]:
            raise ValueError("Display budget exceeded")
    if sum(len(interval(record, i).split()) for i in seen) > 224:
        raise ValueError("Reading budget exceeded")


def interval(record, i):
    a = record["starts"][i]
    b = record["ends"][i]
    if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(record["text"]):
        raise ValueError("Invalid source interval")
    return record["text"][a:b]


def show(record, level, mode):
    validate(record)
    if mode not in ("fold", "history") or level not in range(3):
        raise ValueError("Unknown fold mode or display level")
    active = record["active"][level]
    seen = sorted({i for view in record["active"][: level + 1] for i in view})
    other = sorted(set(seen) - set(active))
    ids = active if mode == "fold" else seen

    def spans(xs):
        return [[record["starts"][i], record["ends"][i]] for i in xs]

    text = " ".join(interval(record, i) for i in ids)
    return dict(
        text=text,
        words=len(text.split()),
        digest=record["digest"],
        mode=mode,
        tier=level,
        spans=spans(ids),
        active_spans=spans(active),
        folded_spans=spans(other),
        folded=[interval(record, i) for i in other],
        distinct_words=sum(len(interval(record, i).split()) for i in seen),
    )
