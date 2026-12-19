"""Short verifiers and paid repairs, preserving the initial request and exact source coordinates."""

from collections import Counter
from copy import copy

import mlx.core as mx

from .address_kernel import kernel


def student(reader, file, size):
    if reader.name != "reader" or reader.layers != 12 or size not in (4, 6, 8):
        raise ValueError("Check teacher or depth")
    model = copy(reader)
    weights = mx.load(str(file))
    prior = {k: v for k, v in reader.w.items() if k.startswith("embeddings.")}
    expected = {
        k: v
        for k, v in reader.w.items()
        if k.startswith("qa_outputs.")
        or (k.startswith("encoder.layer.") and int(k.split(".")[2]) < size)
    }
    if set(expected) != set(weights) or any(
        t.shape != expected[k].shape for k, t in weights.items()
    ):
        raise ValueError("Check student layers and readout weights")
    model.w = {**prior, **{k: v.astype(reader.dtype) for k, v in weights.items()}}
    model.layers = size
    mx.eval(model.w)
    return model


def expense(model, n, width):
    # Rough multiply-add count for dense kernels, normalized to the 384-wide teacher.
    d = model.cfg["hidden_size"]
    h = model.cfg["intermediate_size"]
    extra = model.cfg.get("embedding_size", d)
    tokens = n * width
    states = tokens * model.layers
    linear = states * (4 * d * d + 2 * d * h)
    if extra != d:
        linear += tokens * d * extra
    return dict(
        padded=tokens,
        states=states,
        qkv=states,
        dots=states * width * (d / 384),
        linear=linear / (384**2),
    )


class Compact:
    def __init__(self, teacher, short, rule):
        self.teacher, self.short, self.rule = teacher, short, rule
        self.price = Counter()

    def __call__(self, layout, bridge):
        if layout.cuts:
            raise ValueError("Cannot combine an unrelated prefix with the student")
        ids = layout.ids
        n, width = ids.shape
        y = self.short.predict(ids, layout.types)
        self.price.update(expense(self.short, n, width))
        self.price.update(student_tokens=layout.paid, student_pairs=n)
        if self.rule.kind != "never":
            raw = kernel().decode(y, layout.regions, 30)
            add = self.rule.repair(raw)
            m = int(add.sum())
            if m:
                self.price.update(expense(self.teacher, m, width))
                self.price.update(
                    new_pairs=m,
                    new_tokens=int((layout.regions[add, 2] + 1).sum()),
                    new_padded=m * width,
                )
                # The teacher never receives the student's intermediate representations.
                y[add] = self.teacher.predict(ids[add], layout.types[add])
        return y


class Account:
    def __init__(self, service, short, rule):
        if not service.op or service.rule.at or service.route:
            raise ValueError("Check model and authorization")
        self.base = service
        service.forward = Compact(service.reader.model, short, rule)

    def read(self, requests, tick):
        charge = self.base.forward.price
        charge.clear()
        out, bill = self.base.read(requests, tick)
        if (
            bill.get("raw", 0) != charge["student_tokens"]
            or bill.get("pairs", 0) != charge["student_pairs"]
            or charge["padded"] != bill.get("padded", 0) + charge["new_padded"]
            or charge["new_tokens"] > charge["student_tokens"]
        ):
            raise ArithmeticError("Missing or repeated paid call")
        for key in (
            "padded",
            "states",
            "qkv",
            "linear",
            "dots",
            "student_pairs",
            "student_tokens",
            "new_pairs",
            "new_tokens",
            "new_padded",
        ):
            bill[key] = charge[key]
        bill.update(
            all_passes=bill["student_pairs"] + bill["new_pairs"],
            all_tokens=bill["student_tokens"] + bill["new_tokens"],
        )
        return out, bill
