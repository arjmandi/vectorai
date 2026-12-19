"""A protected word address remains independent of the neural input crop."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from tokenizers import BertWordPieceTokenizer

from .caraway import BASE
from .caraway_features import addr
from .caraway_rank import LIMIT
from .data import CACHE
from .guten import check
from .tulip import digest

FILES = {
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "config.json": "688d980e03e028843d378fb3bf9919dc4b677b24e2a6ef37c97815d5c056151b",
    "model.safetensors": "240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6",
}
SIZE = 256
MAXQ = 60
GROUP = 16
BOUNDARY = 32
MISSING = -10000.0


def crop(count, point, room):
    """The longest physical interval containing point. Equal lengths favor the left."""
    if not len(count):
        return 0, 0
    check(0 <= point < len(count) and room > 0)
    if count[point] > room:
        return 0, 0
    cost = np.cumsum([0, *count], dtype="i")
    if cost[-1] <= room:
        return (0, len(count)) if cost[-1] else (0, 0)
    low = cost.searchsorted(cost[point + 1] - room)
    starts = np.arange(low, point + 1)
    ends = cost.searchsorted(cost[starts] + room, side="right") - 1
    keep = cost[ends] != cost[starts]
    if not keep.any():
        return 0, 0
    begin = starts[keep]
    finish = ends[keep]
    j = np.argmax(finish - begin)
    return int(begin[j]), int(finish[j])


@dataclass
class Sample:
    slot: int
    begin: int
    end: int
    ids: list
    prefix: int
    sizes: np.ndarray
    query: int

    def gather(self, values):
        # The sequence contains CLS, question, SEP, context and last SEP.
        bounds = self.prefix + np.cumsum(np.r_[0, self.sizes], dtype="i")
        check(bounds[-1] == len(self.ids) - 1 and len(bounds) - 1 == self.end - self.begin)
        found = self.sizes > 0
        z = np.full((len(found), 2), MISSING, dtype="f")
        z[found, 0] = values[bounds[:-1][found], 0]
        z[found, 1] = values[bounds[1:][found] - 1, 1]
        return z


class WordReader:
    def __init__(self):
        folder = CACHE / "reader"
        check(all(digest(folder / k) == h for k, h in FILES.items()))
        self.t = BertWordPieceTokenizer(str(folder / "vocab.txt"), lowercase=True)._tokenizer
        self.t.no_padding()
        self.t.no_truncation()
        check([self.t.token_to_id(t) for t in ("[PAD]", "[CLS]", "[SEP]")] == [0, 101, 102])

        tokenizer = self.t

        @lru_cache(maxsize=175000)
        def pieces(w):
            return tuple(tokenizer.encode(w, add_special_tokens=False).ids)

        self.pieces = pieces

    def inputs(self, s, page, points, chosen, independent=False):
        w, ids, cs, a, b = addr(s)
        raw = self.t.encode(s["question"], add_special_tokens=False).ids
        prompt = [101, *raw[:MAXQ], 102]
        check(len(cs) == len(points) and len(chosen) == LIMIT)
        for slot, j in enumerate(chosen):
            if j < 0:
                continue
            u, v = a[j], b[j]
            if u == v:
                continue
            terms = [self.pieces(t) for t in w[u:v]]
            count = [len(t) for t in terms]
            start, end = crop(count, points[j] - u, SIZE - 1 - len(prompt))
            if start == end:
                continue
            body = [x for t in terms[start:end] for x in t]
            pieces = prompt + body + [102]
            check(0 < len(body) and len(pieces) <= SIZE and start + u <= points[j] < end + u)
            if independent:
                text = " ".join(w[u + start : u + end])
                check(body == self.t.encode(text, add_special_tokens=False).ids)
                if len(raw) <= MAXQ:
                    enc = self.t.encode(s["question"], text)
                    check(
                        enc.ids == pieces
                        and enc.type_ids == [0] * len(prompt) + [1] * (len(body) + 1)
                    )
            yield Sample(
                page * LIMIT + slot,
                int(u + start),
                int(u + end),
                pieces,
                len(prompt),
                np.array(count[start:end], dtype="i"),
                len(raw),
            )


def batch(net, examples):
    import torch

    ids = np.zeros((len(examples), max(len(z.ids) for z in examples)), dtype=np.int64)
    type_id = np.zeros_like(ids)
    mask = np.zeros_like(ids)
    for i, z in enumerate(examples):
        ids[i, : len(z.ids)] = z.ids
        type_id[i, z.prefix : len(z.ids)] = 1
        mask[i, : len(z.ids)] = 1
    with torch.inference_mode():
        out = net(
            input_ids=torch.from_numpy(ids),
            token_type_ids=torch.from_numpy(type_id),
            attention_mask=torch.from_numpy(mask),
        )
        pred = torch.stack((out.start_logits, out.end_logits), dim=-1).numpy()
    check(pred.dtype == np.float32 and np.isfinite(pred).all())
    return pred


def network():
    import torch
    from transformers import AutoModelForQuestionAnswering

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    net, info = AutoModelForQuestionAnswering.from_pretrained(
        CACHE / "reader",
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="sdpa",
    )
    check(set(info["unexpected_keys"]) == {"bert.pooler.dense.bias", "bert.pooler.dense.weight"})
    check(not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"])
    check(net.dtype == torch.float32 and next(net.parameters()).device.type == "cpu")
    return net.eval()


def collect(net, samples, slots, compare=False):
    data = np.zeros((slots, 6), "i")
    null = np.zeros((slots, 2), "f")
    seq = [None] * slots
    batch_order = sorted(samples, key=lambda z: len(z.ids))
    high = total = real = pad = diff = cnt = 0
    for i in range(0, len(samples), GROUP):
        rows = batch_order[i : i + GROUP]
        values = batch(net, rows)
        pad += values.shape[0] * values.shape[1]
        for j, s in enumerate(rows):
            size = len(s.ids)
            real += size
            if compare:
                v = batch(net, [s])[0]
                delta = np.abs(v - values[j, :size])
                high = max(high, float(delta.max()))
                total += float(delta.sum(dtype="d"))
                cnt += delta.size
                w = s.gather(v)
                z = s.gather(values[j])
                diff += int(np.any(w.argmax(axis=0) != z.argmax(axis=0)))
            slot = s.slot
            check(0 <= slot < slots and seq[slot] is None)
            data[slot] = (s.begin, s.end, size, s.prefix, s.query, values.shape[1])
            null[slot] = values[j, 0]
            seq[slot] = (s.sizes, s.gather(values[j]))
    ptr = np.cumsum(np.r_[0, data[:, 1] - data[:, 0]], dtype="i")
    sizes = np.empty(ptr[-1], "i")
    score = np.empty((ptr[-1], 2), "f")
    for j, item in enumerate(seq):
        if item is not None:
            pos = slice(ptr[j], ptr[j + 1])
            sizes[pos], score[pos] = item
    check((sizes >= 0).all() and (sizes <= 255).all())
    out = dict(data=data, null=null, ptr=ptr, sizes=sizes.astype("u1"), score=score)
    check(int(data[:, 2].sum()) == real and int(data[:, 5].sum()) == pad)
    return out, dict(
        reads=len(samples),
        words=len(sizes),
        used=real,
        padded=pad,
        maximum=high,
        mean=total / max(cnt, 1),
        changed=diff,
        compared=cnt,
    )


def path(shard, block):
    return BASE / (shard + "-read-%04d.npz" % block)


def captured(row):
    f = path(row["shard"], int(row["block"]))
    check(digest(f) == row["sha"])
    with np.load(f) as z:
        a = dict(z)
    check(
        a["ptr"][-1] == int(row["words"]) == len(a["score"]) == len(a["sizes"])
        and (a["data"][:, 2] > 0).sum() == int(row["reads"])
        and len(a["data"]) == LIMIT * int(row["pages"])
    )
    return a
