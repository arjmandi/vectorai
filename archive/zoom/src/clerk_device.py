"""Fresh inference from the actual words. No reader receives a label or saved observation."""

from time import perf_counter

import mlx.core as mx
import numpy as np
from safetensors import safe_open

from . import clerk
from .data import CACHE
from .enumeration import DIR, encode
from .enumeration_addresses import encode as pack
from .pupil_data import package, weights
from .pupil_model import forward as pupil
from .pupil_model import legacy
from .tally_choice import LEVELS
from .tally_data import batch, divide, ordering
from .tally_data import encode as large_encode
from .tally_display import enumerated
from .tally_io import weights as trained
from .tally_model import arrays, cast, forward

LIMIT = 3072


def tick():
    mx.synchronize()
    return perf_counter()


class Network:
    def __init__(self, family, depth, dtype=mx.float16):
        self.depth = depth
        self.large = family == "teacher"
        self.small = family == "small"
        self.dtype = dtype
        path = CACHE / ("roberta" if self.large else "reader") / "model.safetensors"
        name = ("roberta" if self.large else "bert") + ".embeddings.word_embeddings.weight"
        with safe_open(str(path), framework="numpy") as f:
            self.lookup = mx.array(f.get_tensor(name)).astype(dtype)
        if self.small:
            w = legacy(mx.load(str(DIR / "ends-4.safetensors")))
        else:
            w = mx.load(str(trained(4) if self.large else weights(family, 4)))
        self.w = cast(w, dtype)
        mx.eval(self.lookup, self.w)

    def one(self, items):
        if self.large:
            x = arrays(batch(items))
            y = forward(self.w, self.lookup, x, stop=self.depth, dtype=self.dtype)
        else:
            x = tuple(map(mx.array, package(items)))
            y = pupil(
                self.w, self.lookup, x, stop=self.depth, dtype=self.dtype, endpoints_only=self.small
            )
        scores, heads = y[-1]
        mx.eval(scores, heads)
        return np.asarray(scores), np.asarray(heads), x[0].size

    def serve(self, items):
        if not items:
            return [], 0
        order = [i for chunk in ordering(items) for i in chunk]
        results = [None] * len(items)
        padded = 0
        for g in divide(items, order, LIMIT):
            scores, heads, n = self.one([items[i] for i in g])
            padded += n
            for j, i in enumerate(g):
                results[i] = (scores[j, : len(items[i].owner)].copy(), heads[j].copy())
        if any(z is None for z in results):
            raise ArithmeticError("Missing scored request")
        return results, padded


class Reader:
    def __init__(self, procedure, d, estimators=(), alpha=0.0, classes=(), dtype=mx.float16):
        self.procedure = procedure
        self.decision = d
        self.estimators = estimators
        self.alpha = alpha
        self.classes = classes
        self.first = Network("small" if procedure.old else procedure.family, procedure.depth, dtype)
        self.second = Network("teacher", 12, dtype) if procedure.both else None

    def queue(self, xs, check=False):
        if not 1 <= len(xs) <= 512:
            raise ValueError("Check queue size")
        p = self.procedure
        n = len(xs)
        start = tick()
        a = [encode(x) for x in xs] if p.old or not p.teacher else []
        b = [large_encode(x) for x in xs] if p.teacher else []
        inputs = a or b
        if p.both:
            charge = clerk.bill(a, b)
            cost = int(charge[:, 0].sum())
            tokens = int(charge[:, 2].sum())
        else:
            rows = [clerk.line(x, 768 if p.teacher else 384) for x in inputs]
            cost = sum(v[0] for v in rows) * p.depth // 12
            tokens = sum(v[1] for v in rows)
        ready = tick()
        scores, first = self.first.serve(inputs)
        observed = tick()
        second = 0
        bought = np.zeros(n, bool)
        if p.both:
            local = [clerk.short(x, obs) for x, obs in zip(xs, scores, strict=True)]
            bought = clerk.select(local, charge, self.alpha, self.estimators, p)
            cost += int(charge[bought, 1].sum())
            tokens += int(charge[bought, 3].sum())
            if check:
                clerk.verify_order(local, charge, self.alpha, self.estimators, p, bought)
            chosen = tick()
            late, second = self.second.serve(
                [item for item, keep in zip(b, bought, strict=True) if keep]
            )
            complete = tick()
            answers = clerk.combine(xs, local, bought, late, self.decision, self.classes)
        else:
            chosen = complete = observed

            def output(x, v):
                return clerk.old_show(x, v) if p.old else clerk.refined(x, v, self.decision)

            answers = [output(x, v) for x, v in zip(xs, scores, strict=True)]
        compiled = tick()
        count = sum(clerk.validate(x, y) for x, y in zip(xs, answers, strict=True))
        packed = tuple(pack(list(parts)) for parts in zip(*answers, strict=True))
        end = tick()
        if check:
            self.audit(
                xs, scores, answers, bought, local if p.both else None, late if p.both else None
            )
        return (
            packed,
            bought,
            dict(
                n=n,
                first_pieces=first,
                second_pieces=second,
                padded=first + second,
                tokens=tokens,
                operations=cost,
                upgrades=int(bought.sum()),
                output=count,
                encode=ready - start,
                first=observed - ready,
                priority=chosen - observed,
                second=complete - chosen,
                decision=compiled - complete,
                pack=end - compiled,
                seconds=end - start,
            ),
        )

    def audit(self, xs, scores, answers, bought, local, late):
        from .enumeration_addresses import Surface
        from .revision_area import LEVELS as EARLY
        from .revision_inputs import Design

        d = self.decision
        k = 0
        for i, (x, a, shown) in enumerate(zip(xs, scores, answers, strict=True)):
            if self.procedure.both or self.procedure.old:
                initial = local[i] if local else clerk.short(x, a)
                m = initial.menu
                if bought[i]:
                    obs = late[k]
                    k += 1
                    alt = clerk.pair(x, initial, d, clerk.raw(obs, d))
                    design = Design.from_rows([alt])
                    probs = [
                        net.predict_proba(z, thread_count=1)[:, 1] if len(z) else np.empty(0)
                        for net, z in zip(
                            self.classes, (design.empty, design.examples), strict=True
                        )
                    ]
                    m = design.assign(*probs, np.ones(1, bool))[0]
                reference = tuple(m.spans(t) for _, t in EARLY)
            else:
                surface = Surface.from_request(x)
                panel, prior = d.menu(x, clerk.raw(a, d))
                reference = tuple(
                    surface.convert(enumerated(x, panel, prior, round(d.price + t, 3)))
                    for t in (0.125, 0.0, -0.125)
                )
            if reference != shown or len(shown) != len(LEVELS):
                raise ArithmeticError("Pilot decision mismatch")
        if k != bought.sum():
            raise ArithmeticError("Missing check")
