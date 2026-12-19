"""Separate story and request encoders, late interaction, and a joint reader."""

from dataclasses import dataclass
from math import ceil
from time import perf_counter as clock

import numpy as np

from .voice_encoder import digest

PROMPT = "Represent this sentence for searching relevant passages: "
PAD = 0
CLS = 101
SEP = 102


def require(ok):
    if not ok:
        raise ValueError("Invalid story encoder input")


def runs(content, room):
    require(len(content) > 0 and 1 <= room <= 510)
    count = ceil(len(content) / room)
    for i in range(count):
        yield content[i * len(content) // count : (i + 1) * len(content) // count]


def unit(x):
    y = np.asarray(x, dtype="f")
    norm = np.linalg.norm(y, axis=-1, keepdims=True)
    require(np.isfinite(norm).all() and (norm > 1e-10).all())
    return y / norm


@dataclass
class Call:
    index: int
    left: list
    right: list

    @property
    def length(self):
        return 2 + len(self.left) + (1 + len(self.right) if self.right else 0)


def pack(events, batch=32, max_tokens=4096):
    require(len(events) > 0 and batch >= 1)
    order = sorted(range(len(events)), key=lambda i: events[i].length)
    i = 0
    while i < len(order):
        top = min(i + batch, len(order))
        while top > i and events[order[top - 1]].length * (top - i) > max_tokens:
            top -= 1
        require(top > i)
        keep = order[i:top]
        w = events[keep[-1]].length
        require(w <= 512)
        x = np.zeros((len(keep), w), "i8")
        types = np.zeros_like(x)
        for k, r in enumerate(keep):
            z = events[r]
            words = [CLS, *z.left, SEP]
            if z.right:
                types[k, len(words) : z.length] = 1
                words.extend([*z.right, SEP])
            require(z.left and len(words) == z.length and PAD not in words)
            x[k, : len(words)] = words
        yield keep, x, types
        i = top


def call_cost(events):
    return dict(
        pieces=sum(z.length for z in events),
        chunks=len(events),
        peak=max(z.length for z in events),
        padded=0,
        calls=0,
    )


def evaluate(events, reader, joint):
    stats = call_cost(events)
    results = [None] * len(events)
    for keep, x, types in pack(events):
        stats["padded"] += x.size
        stats["calls"] += 1
        y = np.asarray(reader(x, types))
        require(np.isfinite(y).all() and len(y) == len(keep))
        for i, k in enumerate(keep):
            if joint:
                results[k] = float(y[i])
            else:
                results[k] = y[i, : events[k].length - 1].copy()
    require(all(x is not None for x in results))
    return results, stats


def pairs(q, d, addr):
    events = []
    for i, (r, j) in enumerate(addr):
        require(0 <= r < len(q) and 0 <= j < len(d) and 0 < len(q[r]) < 509)
        for seq in runs(d[j], 509 - len(q[r])):
            events.append(Call(i, q[r], seq))
    return events


def joint_read(q, d, addr, reader):
    events = pairs(q, d, addr)
    values, stats = evaluate(events, reader, True)
    y = np.full(len(addr), -np.inf, dtype="f")
    np.maximum.at(y, [e.index for e in events], values)
    require(np.isfinite(y).all())
    return y, stats


@dataclass
class Vectors:
    first: np.ndarray
    token: np.ndarray
    ids: np.ndarray
    offsets: np.ndarray
    stats: dict


def encode(ids, reader, prefix=()):
    events = []
    for i, seq in enumerate(ids):
        for chunk in runs(seq, 510 - len(prefix)):
            events.append(Call(i, [*prefix, *chunk], []))
    parts, stats = evaluate(events, reader, False)
    first = np.zeros((len(ids), parts[0].shape[-1]), float)
    blocks = []
    for e, r in zip(events, parts, strict=True):
        t = r[len(prefix) + 1 :]
        require(len(t) == len(e.left) - len(prefix))
        first[e.index] += len(t) * unit(r[0])
        blocks.append(t)
    z = unit(np.concatenate(blocks))
    costs = np.array([len(row) for row in ids])
    offsets = np.cumsum(np.r_[0, costs])
    require(len(z) == offsets[-1])
    return Vectors(unit(first), z, np.concatenate(ids), offsets, stats)


def channels(q, d, block=160):
    """Late interaction maxima, relative competition, and token agreement."""
    require(block > 0 and q.token.shape[1] == d.token.shape[1])
    raw = q.first @ d.first.T
    out = {"bge": raw}
    groups = d.offsets[:-1]
    require(len(groups) == len(d.first) >= 2)
    extent = np.diff(d.offsets)
    # All comparisons below are per request. Other questions have no influence.
    best = []
    same = []
    diff = []
    for j in range(0, len(q.token), block):
        part = q.token[j : j + block] @ d.token.T
        best.append(np.maximum.reduceat(part, groups, axis=1))
        match = q.ids[j : j + block, None] == d.ids
        same.append(np.maximum.reduceat(np.where(match, part, np.float32(-2)), groups, axis=1))
        diff.append(np.maximum.reduceat(np.where(~match, part, np.float32(-2)), groups, axis=1))
    v = np.concatenate(best)
    eq = np.concatenate(same)
    not_eq = np.concatenate(diff)
    require(v.shape == (len(q.ids), len(d.first)) and np.array_equal(v, np.maximum(eq, not_eq)))
    flag = eq > -1.5
    info = np.log((len(extent) + 0.5) / (flag.sum(axis=1, keepdims=True) + 0.5))
    advantage = v - v.max(axis=1, keepdims=True)
    qgroups = q.offsets[:-1]

    def total(x):
        return np.add.reduceat(x, qgroups, axis=0)

    def avg(x):
        return total(x) / np.diff(q.offsets)[:, None]

    def weighted(x, w):
        return total(x * w) / np.maximum(total(w), 1e-7)

    def contrast(x):
        exp = np.exp(advantage * x)
        return avg(exp / exp.sum(axis=1, keepdims=True))

    out.update(
        late=avg(v),
        rare=weighted(v, info),
        minimum=np.minimum.reduceat(v, qgroups, axis=0),
        maximum=np.maximum.reduceat(v, qgroups, axis=0),
        exact=avg(flag.astype(float)),
        eq_cos=avg(eq.clip(0, 1)),
        eq_win=avg((eq >= not_eq).astype(float)),
        other=avg(not_eq.clip(-1, 1)),
        contextual=weighted(v, (~flag).astype(float)),
        gap=avg(np.exp(20 * advantage)),
        vote=avg((advantage == 0).astype(float)),
        soft=contrast(10),
        sharp=contrast(50),
    )
    require(all(x.shape == raw.shape and np.isfinite(x).all() for x in out.values()))
    return out


class Engine:
    def __init__(self, path, joint):
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModel, AutoModelForSequenceClassification

        torch.set_num_threads(1)
        self.model = (
            (AutoModelForSequenceClassification if joint else AutoModel)
            .from_pretrained(str(path), local_files_only=True)
            .cpu()
            .eval()
        )
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.joint = joint
        self.prefix = self.ids([PROMPT])[0] if not joint else []
        self.files = {
            p: digest(path / p) for p in ("config.json", "model.safetensors", "tokenizer.json")
        }
        require(self.model.config.num_hidden_layers == (6 if joint else 12))
        for symbol, i in (("[CLS]", CLS), ("[SEP]", SEP), ("[PAD]", PAD)):
            require(self.tokenizer.token_to_id(symbol) == i)

    def ids(self, texts):
        return [r.ids for r in self.tokenizer.encode_batch(list(texts), add_special_tokens=False)]

    def __call__(self, x, types):
        import torch

        inp = torch.from_numpy(x)
        with torch.inference_mode():
            y = self.model(
                input_ids=inp,
                attention_mask=(inp != PAD).long(),
                token_type_ids=torch.from_numpy(types),
            )
            return y.logits[:, 0].numpy() if self.joint else y.last_hidden_state.numpy()

    def prepare(self, text, question):
        require(not self.joint)
        return encode(self.ids(text), self, self.prefix if question else ())


def measure(engine, book):
    t0 = clock()
    if engine.joint:
        d = engine.ids(book.sections)
        q = engine.ids(book.queries)
        addr = np.indices((len(q), len(d))).reshape(2, -1).T
        ts = clock()
        vals, stats = joint_read(q, d, addr, engine)
        scores = {"joint": vals.reshape(len(q), len(d))}
        stats.update(setup=ts - t0, read=clock() - ts)
    else:
        d = engine.prepare(book.sections, False)
        ts = clock()
        q = engine.prepare(book.queries, True)
        tr = clock()
        scores = channels(q, d)
        tc = clock()
        stats = {
            **{"story_" + k: v for k, v in d.stats.items()},
            **{"query_" + k: v for k, v in q.stats.items()},
        }
        stats.update(
            prepare=ts - t0,
            encode=tr - ts,
            score=tc - tr,
            first_bytes=d.first.nbytes,
            all_bytes=sum(x.nbytes for x in (d.first, d.token, d.ids, d.offsets)),
        )
    return scores, stats
