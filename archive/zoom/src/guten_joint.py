"""Issue only the requested neural calls. Keep exact positions under word splits."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .guten import check
from .native import extension

VARIANTS = {"cross": "msmarco", "modern": "ettin", "whole": "ettin", "reader": "reader"}
CAPS = {"cross": 512, "modern": 512, "whole": 1024, "reader": 512}
KEEP = 8
SPAN = 30


@dataclass
class Call:
    at: int
    part: int
    left: int
    right: int
    encoding: object = None

    @property
    def length(self):
        return len(self.encoding.ids)


def dispatch(shelf, questions, idx, whole, tokenizer, limit):
    check(idx.ndim == 2 and len(idx) == len(questions) and idx.size > 0)
    width = idx.shape[1]
    pending = []
    for i, c in enumerate(idx.ravel()):
        if whole:
            check(0 <= c < len(shelf.chunks))
            j, a, b = c, shelf.ptr[c], shelf.ptr[c + 1]
        else:
            check(0 <= c < len(shelf.lo))
            j, a, b = shelf.parent[c], shelf.lo[c], shelf.hi[c]
        pending.append(Call(i, int(j), int(a), int(b)))
    final = []
    while pending:
        prompts = [(questions[t.at // width], shelf.cut(t.part, t.left, t.right)) for t in pending]
        more = []
        for r, v in zip(pending, tokenizer.encode_batch(prompts), strict=True):
            if len(v.ids) > limit:
                check(r.right - r.left > 1, "A full question and one word exceed the model")
                mi = (r.left + r.right) // 2
                more.extend([Call(r.at, r.part, r.left, mi), Call(r.at, r.part, mi, r.right)])
            else:
                r.encoding = v
                final.append(r)
        pending = more
    final.sort(key=lambda t: (t.at, t.left))
    for p, q in zip(final, final[1:], strict=False):
        if p.at == q.at:
            check(p.right == q.left)
    return final


def batches(calls, pad, limit):
    ordered = sorted(calls, key=lambda x: x.length)
    i = 0
    while i < len(calls):
        stop = min(i + 32, len(ordered))
        while True:
            n = min(limit, ((ordered[stop - 1].length + 7) // 8) * 8)
            if (stop - i) * n <= 4096:
                break
            stop -= 1
        check(stop > i)
        active = ordered[i:stop]
        x = np.full((len(active), n), pad, "i4")
        t = np.zeros_like(x)
        for j, r in enumerate(active):
            x[j, : r.length] = r.encoding.ids
            t[j, : r.length] = r.encoding.type_ids
        yield active, x, t
        i = stop


def addresses(shelf, call, offsets):
    check(len(offsets) > 0)
    cuts = np.asarray(offsets, dtype=int) + shelf.begin[call.left]
    check((cuts[:, 0] < cuts[:, 1]).all() and (cuts[:, 0] >= shelf.begin[call.left]).all())
    start = shelf.end[call.left : call.right].searchsorted(cuts[:, 0], side="right") + call.left
    stop = shelf.begin[call.left : call.right].searchsorted(cuts[:, 1], side="left") + call.left
    check(
        (start < stop).all()
        and (stop <= call.right).all()
        and (cuts[:, 1] <= shelf.end[call.right - 1]).all()
    )
    return start, stop, cuts


def best_starts(scores, first, last, k=KEEP):
    """Truncate the temperature-two start distribution, retaining its original mass."""
    n = len(scores)
    check(scores.shape == (n, 2) and len(first) == len(last) == n and n > 0)
    # Summing the probabilities over legal ends gives each start's mass.
    s = scores.astype("d") / 2
    end_weight = np.exp(s[:, 1] - s[:, 1].max())
    # Sum positive weights directly. Two nearly equal prefixes can cancel.
    tail = np.convolve(end_weight, np.ones(SPAN), mode="full")[SPAN - 1 : SPAN - 1 + n]
    mass = np.exp(s[:, 0] - s[:, 0].max()) * tail
    check(mass.sum() > 0)
    mass /= mass.sum()
    best = np.argsort(-mass, kind="stable")[:k]
    end = np.array([i + np.argmax(scores[i : i + SPAN, 1]) for i in best])
    z = np.zeros((k, 3), "f")
    z[: len(best)] = np.column_stack([first[best], last[end], mass[best]])
    return z


def decode(shelf, calls, out):
    info = []
    lengths = []
    for t in calls:
        ids = t.encoding.sequence_ids
        lo = ids.index(1)
        n = ids.count(1)
        check(n > 0 and ids[lo : lo + n] == [1] * n)
        info.append((lo, n))
        lengths.append(n)
    lengths = np.array(lengths, "i4")
    x = np.zeros((len(calls), int(max(lengths)), 3), "f")
    for j, (lo, n) in enumerate(info):
        x[j, :n, :2] = out[j, lo : lo + n]
    packet, features = extension("quote_stats").stats(x, lengths, SPAN, True, False)
    for j, (t, (lo, n)) in enumerate(zip(calls, info, strict=True)):
        start, stop, pos = addresses(shelf, t, t.encoding.offsets[lo : lo + n])
        a, b = packet[j, :2].astype(int)
        logits = x[j, :n, :2]
        raw = float(logits[a, 0] + logits[b - 1, 1])
        null = float(out[j, 0, 0] + out[j, 0, 1])
        coords = np.array(
            [start[a], stop[b - 1], pos[a, 0], pos[b - 1, 1], a, b, n, t.length], "i4"
        )
        other = np.r_[logits[a, 0], logits[b - 1, 1], null, packet[j, 4], features[j]].astype("f")
        yield raw, raw - null, coords, other, best_starts(logits, start, stop)


def evaluate(net, shelf, questions, idx, variant):
    check(variant in VARIANTS and net.name == VARIANTS[variant])
    t = clock()
    cap = CAPS[variant]
    net.t.no_truncation()
    net.t.no_padding()
    calls = dispatch(shelf, questions, idx, variant == "whole", net.t, cap)
    prepared = clock()
    result = np.full(idx.size, -np.inf)
    reader = variant == "reader"
    details = {}
    if reader:
        details = dict(
            raw=np.full(idx.size, -np.inf),
            coords=np.zeros((idx.size, 8), "i4"),
            other=np.zeros((idx.size, 28), "f"),
            starts=np.zeros((idx.size, KEEP, 3), "f"),
        )
    work = np.zeros((idx.size, 2), "i4")
    devices = 0.0
    launches = 0
    padded = 0
    for active, ids, types in batches(calls, net.pad, cap):
        v = clock()
        y = net.predict(ids, types)
        devices += clock() - v
        check(np.isfinite(y).all() and len(y) == len(active))
        launches += 1
        padded += ids.size
        for c in active:
            work[c.at, 0] += c.length
            work[c.at, 1] += 1
        if reader:
            for c, (raw, margin, coords, other, starts) in zip(
                active, decode(shelf, active, y), strict=True
            ):
                i = c.at
                details["raw"][i] = max(details["raw"][i], raw)
                if margin > result[i] or (
                    margin == result[i] and coords[0] < details["coords"][i, 0]
                ):
                    result[i] = margin
                    details["coords"][i] = coords
                    details["other"][i] = other
                    details["starts"][i] = starts
        else:
            np.maximum.at(result, [c.at for c in active], y)
    details["margin" if reader else variant] = result
    check(all(np.isfinite(z).all() for z in details.values()) and (work > 0).all())
    details[variant + "_work"] = work
    fields = {k: a.reshape((*idx.shape, *a.shape[1:])) for k, a in details.items()}
    seconds = clock() - t
    stats = dict(
        pairs=idx.size,
        calls=len(calls),
        split=int((work[:, 1] > 1).sum()),
        batches=launches,
        tokens=int(work[:, 0].sum()),
        padded=padded,
        max_length=max(t.length for t in calls),
        prepare=prepared - t,
        model=devices,
        other=seconds - (prepared - t) - devices,
        seconds=seconds,
    )
    return fields, stats
