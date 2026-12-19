"""Live service for new intervention requests. Its inputs contain no reference responses."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .edge_reader import Packing, pack
from .occlusion import THRESHOLD, case, read
from .occlusion_decide import optimize
from .occlusion_field import Source, encode, shared
from .occlusion_sparse import all_omissions
from .occlusion_view import D, combine, opportunities

SERVICES = ("full", "plain", "focus", "field", "depth0")


@dataclass(frozen=True)
class Book:
    blocks: list
    offsets: np.ndarray
    titles: np.ndarray
    sentences: np.ndarray
    eligible: np.ndarray
    membership: np.ndarray
    inventory: tuple
    proposals: object
    rough: object
    timing: dict


def flat(ys):
    return np.r_[0, np.cumsum(list(map(len, ys)))], np.concatenate(ys).astype("<i4", copy=False)


def memory(arrays):
    return sum(a.nbytes for a in arrays)


def visible_bytes(records):
    # Portable equivalent for tokens, sentence codes and mention positions, with offsets.
    return sum(
        4 * (2 * len(r.tokens) + len(r.locations) + 1 + sum(map(len, r.locations))) for r in records
    )


def present(reader, x, att, block, which):
    lines = np.asarray(block.lines)
    selected = np.setdiff1d(lines, [-1])
    if which == "plain":
        n = len(block.locations)
        focus = np.zeros((len(selected), n * (n - 1)), "f")
    else:
        _, clues = reader.subjects(x, att, block.locations)
        focus = shared(clues, lines)[selected]
    return Source(selected, None, focus)


@torch.inference_mode()
def prepare(reader, docs, method, limit=None):
    if method not in SERVICES:
        raise ValueError("Check the service")
    totals = dict(pack=0.0, encode=0.0, feature=0.0, head=0.0, merge=0.0)
    chunks, blocks, responses, rough = [], [], [], []
    offsets = [0]
    titles, lines, valid = [], [], []
    membership = [0]
    for j, item in enumerate(docs):
        start = perf_counter()
        block = pack(item, Packing())
        blocks.append(block)
        a = perf_counter()
        if method == "field":
            curve, saved, att, y = encode(reader, block)
            x = saved[0]
            del saved
        else:
            x, att = reader.encode(block)
            y = reader.read(x, att, block)
        encoded = perf_counter()
        raw = y.numpy()
        offset = offsets[-1]
        offsets.append(offset + len(raw))
        responses.append((np.flatnonzero(raw > THRESHOLD) + D * offset).astype("i"))
        if method != "full":
            if method != "field":
                curve = present(reader, x, att, block, method)
            panel = opportunities(
                item, block, raw, curve, j, offset, include_motion=method == "field", limit=limit
            )
            chunks.append(panel)
            kept = panel.costs["pairs"] > 0
            rows = panel.costs["sentence"]
        else:
            ids = sorted(set(block.lines) - {-1})[:limit]
            seq = [[block.lines[k] for k in group] for group in block.locations]
            kept = [sum(any(s != r for s in g) for g in seq) >= 2 for r in ids]
            rows = ids
        valid.extend(kept)
        lines.extend(rows)
        titles.extend([j] * len(rows))
        membership.append(len(lines))
        b = perf_counter()
        if method == "depth0":
            rough.append(all_omissions(reader, block, panel, x, att, offset, limit))
        del x, att, y, raw
        totals["pack"] += a - start
        totals["encode"] += encoded - a
        totals["feature"] += b - encoded
        totals["head"] += perf_counter() - b
    t = perf_counter()
    panel = combine(chunks).check() if chunks else None
    prior = np.concatenate(rough) if rough else None
    original = flat(responses)
    totals["merge"] = perf_counter() - t
    return Book(
        blocks,
        np.asarray(offsets),
        np.asarray(titles),
        np.asarray(lines),
        np.asarray(valid, bool),
        np.asarray(membership),
        original,
        panel,
        prior,
        totals,
    )


def choose(book, method, model, columns, share):
    if method == "full":
        if model is not None or share != 1:
            raise ValueError("Exhaustive comparison must receive every call")
        return book.eligible.copy(), None, None
    if book.proposals is None or method not in SERVICES:
        raise ValueError("Missing request estimates")
    family = "focus" if method == "depth0" else method
    keys, matrix = book.proposals.matrix(family, book.rough)
    if list(keys) != list(columns):
        raise ValueError("Inputs do not match model order")
    p = model.predict_proba(matrix, thread_count=1)[:, 1]
    result = optimize(p, book.proposals.ptr, book.eligible, share)
    return result.reads, result.changed, p


def read_keys(z, rows, shift):
    if z.shape != (len(rows), D):
        raise ValueError("Incorrect number of relationships")
    k, r = np.nonzero(z > THRESHOLD)
    return ((rows[k] + shift) * D + r).astype("<i4")


@torch.inference_mode()
def deliver(reader, book, reads, changed):
    p = book.proposals
    if np.any(~book.eligible & reads):
        raise ValueError("Cannot spend on an empty request")
    proposed = ((p.raw > THRESHOLD) != changed) if changed is not None else None
    output = []
    price = np.zeros(len(book.eligible))
    for j, block in enumerate(book.blocks):
        start, stop = book.membership[j : j + 2]
        saved = None
        for seq in range(start, stop):
            t = perf_counter()
            if reads[seq]:
                if saved is None:
                    # Recreate the original absolute positions from the compact record.
                    saved = {12: reader.start(block.tokens)}
                event = case(block, int(book.sentences[seq]))
                raw = read(reader, event, saved, None, 12).numpy()
                ids = read_keys(raw, event.rows, book.offsets[j])
                del raw, event
            elif book.eligible[seq]:
                if proposed is None:
                    raise ValueError("Every nonempty case needs a prediction or a read")
                i, k = p.ptr[seq : seq + 2]
                ids = p.keys[i:k][proposed[i:k]]
            else:
                ids = np.empty(0, "i")
            output.append(ids)
            price[seq] = perf_counter() - t
    index, keys = flat(output)
    if len(index) != len(book.eligible) + 1:
        raise ArithmeticError("Request lost")
    return index, keys, price
