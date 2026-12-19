"""Choose the subset of windows that deserves the last six layers of the menu reader."""

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .clause_data import batches, stack

RULES = ("original", "permuted", "peak", "boundary", "variance", "hazard", "relative", "sign")
NAMES = ["early", "full"] + [
    f"{key}_{power}_{eighth}" for key in RULES for power in (0, 1) for eighth in range(1, 8)
]
QUALITY = ("map", "p80", "acc", "e", "c")


def static(key):
    return key in ("early", "full") or key.split("_")[0] in RULES[:2]


def fraction(key):
    if key in ("early", "full"):
        return 0 if key == "early" else 8
    if key not in NAMES:
        raise ValueError(f"Unknown menu exit policy {key!r}")
    return int(key.split("_")[2])


def choose(outcomes):
    """Select by measured cost including rounding and all initial work."""
    index = {x["policy"]: x for x in outcomes}
    full = index["full"]
    cheap = min(
        (s for s in outcomes if all(s[k] >= full[k] - 0.01 for k in QUALITY)),
        key=lambda s: (s["layer_tokens"], -s["mean"], s["policy"]),
    )
    half = min(
        (s for s in outcomes if fraction(s["policy"]) == 4),
        key=lambda s: (-s["mean"], s["policy"]),
    )
    return {"selected": cheap["policy"], "half": half["policy"]}


def priority(views, early, key):
    """A positive priority for each window. No label, full-model value or document ID."""
    n = len(views)
    if key == "original":
        return np.arange(n, 0, -1, dtype=float)
    if key == "permuted":
        packed = tuple(np.asarray(p.tokens, "<i4").tobytes() for p in views)
        seed = hashlib.sha256(b"".join(packed)).digest()
        order = sorted(range(n), key=lambda i: hashlib.sha256(seed + i.to_bytes(8, "big")).digest())
        return (n - np.argsort(order)).astype(float)
    start = [p.spans[0] for p in views]
    rows = early[start[0] : views[-1].spans[-1] + 1]
    if not np.isfinite(rows).all():
        raise ValueError("Incomplete six-layer readout")
    cuts = np.subtract(start, start[0])
    a = rows[..., 0].astype(float)
    peak = np.maximum.reduceat(a.max(axis=1), cuts)
    if key == "peak":
        return expit(peak)
    if key == "boundary":
        return expit(-np.minimum.reduceat(np.abs(a).min(axis=1), cuts))
    z = a - np.log(6.0)
    p = expit(z)
    if key == "variance":
        value = p * (1 - p)
    elif key == "hazard":
        value = np.logaddexp(0.0, z)
    elif key == "relative":
        high = np.maximum.reduceat(p, cuts, axis=0)
        return (high / np.maximum(1e-300, high.max(axis=0))).sum(1)
    elif key == "sign":
        pos = expit(rows[..., 1].astype(float))
        value = p * pos * (1 - pos)
    else:
        raise ValueError("Unknown observation")
    return np.add.reduceat(value.sum(1), cuts)


def order(views, early, policy):
    if policy in ("early", "full"):
        return np.arange(len(views), dtype=int)
    fraction(policy)
    key, power, _ = policy.split("_")
    values = priority(views, early, key)
    if int(power):
        values /= np.asarray(list(map(len, views)), dtype=float)
    return np.argsort(-values, kind="stable")


def buy(groups, early, policy):
    eighth = fraction(policy)
    out = []
    for doc in groups:
        count = (eighth * len(doc) + 7) // 8
        selected = np.sort(order(doc, early, policy)[:count])
        out.extend(doc[i] for i in selected)
    return out


def fill(paid, first, last):
    """Use only the last-outlet rows that were purchased."""
    out = first.copy()
    rows = np.array([s for p in paid for s in p.spans], int)
    out[rows] = last[rows]
    return np.stack((first, out))


def describe(groups, selected):
    all_windows = [p for d in groups for p in d]
    total = sum(map(len, all_windows))
    extra = sum(map(len, selected))
    return dict(
        windows=len(all_windows),
        late_windows=len(selected),
        first=total,
        extra=extra,
        layer_tokens=(total + extra) * 6,
        work=(total + extra) / (2 * total),
    )


@dataclass
class Work:
    early: int = 0
    late: int = 0
    early_batches: int = 0
    late_batches: int = 0
    padded: int = 0
    cache_peak: int = 0

    def add(self, shape, last):
        n = shape[0] * shape[1]
        self.padded += 6 * n
        if last:
            self.late_batches += 1
            self.late += shape[0]
        else:
            self.early_batches += 1
            self.early += shape[0]


def staged(net, groups, n, policy, maximum=1152, block=8):
    """Run the actual BERT layers. Release each block as soon as its choices are made.

    Cache keys are first span positions, unique in the disjoint pack partition. A skipped
    window receives zero calls to layers 7-12. Inputs are never padded beyond the current bag.
    """
    import torch

    if block < 1:
        raise ValueError("Positive document block size required")
    if net.training or len(net.net.encoder.layer) != 12:
        raise ValueError("The encoder must have twelve layers and be in evaluation mode")
    if [s for d in groups for p in d for s in p.spans] != list(range(n)):
        raise ValueError("Span rows must be partitioned in order")
    fraction(policy)
    output = np.full((2, n, 17, 4), np.nan, np.float32)
    work, chosen = Work(), []
    with torch.inference_mode():
        for i in range(0, len(groups), block):
            docs = groups[i : i + block]
            views = [p for g in docs for p in g]
            cache = {}
            for part in range(2):
                if part:
                    views = buy(docs, output[0], policy)
                    chosen.extend(views)
                for bag in batches(views, maximum=maximum):
                    x, ix, prev, last, tok, counts = map(torch.from_numpy, stack(bag))
                    work.add(x.shape, part)
                    if part:
                        h = torch.zeros((*x.shape, net.net.config.hidden_size), dtype=torch.float32)
                        for j, p in enumerate(bag):
                            h[j, : len(p)] = cache.pop(p.spans[0])
                    else:
                        h = net.net.embeddings(input_ids=x)
                    mask = None
                    if (x == 0).any():
                        mask = (x == 0)[:, None, None, :].to(h.dtype) * torch.finfo(h.dtype).min
                    for k in range(6 * part, 6 * part + 6):
                        result = net.net.encoder.layer[k](h, attention_mask=mask)
                        h = result[0] if isinstance(result, tuple) else result
                    head = net.second if part else net.first
                    logits = head(h, last, tok, counts).numpy()
                    output[part, ix.numpy()] = logits
                    if not part:
                        output[1, ix.numpy()] = logits
                        if policy != "early":
                            for j, p in enumerate(bag):
                                cache[p.spans[0]] = h[j, : len(p)].clone()
                if not part:
                    work.cache_peak = max(
                        work.cache_peak, sum(h.numel() * h.element_size() for h in cache.values())
                    )
            cache.clear()
    if not np.isfinite(output).all():
        raise ValueError("Missing or non-finite readout")
    return output, chosen, dict(**describe(groups, chosen), **vars(work))
