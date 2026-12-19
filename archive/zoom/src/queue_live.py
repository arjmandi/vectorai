"""End-to-end, answer-blind serving for the three 10,000-request panels."""

from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from . import aperture, gather, lens
from . import squadshifts_device as device
from .beacon import full_fees, observation, require
from .beacon_field import POWERS, SIZE
from .courier_contract import tags, validate_lists
from .dividend import Context
from .nearby import Streams, design
from .paid_spans import visible
from .queue_budget import FIELD, SCHEDULES, Delivery, Purchases, decide, exhaustive
from .quote_batch import Batch, Source
from .rank_forecast import opening
from .trail import verify_trace

BLOCK = 128
CATEGORIES = ("direct", "single", "field")
CLOCKS = (
    "retrieval",
    "locator",
    "projection",
    "neighborhood",
    "prediction",
    "proposal",
    "reading",
    "decisions",
    "format",
)


def now():
    mx.synchronize()
    return clock()


def category(method):
    require(method in (*FIELD, "earlier", "eight"), "Unknown reader")
    return "field" if method in FIELD else "single" if method == "earlier" else "direct"


def create(folder, nets, docs, kind):
    encoder, network, head = nets
    require(kind in CATEGORIES and not folder.exists(), "Need a fresh collection")
    start = now()
    if kind == "field":
        size = device.write_index(folder, encoder, head, docs)
    else:
        size = lens.write(folder, encoder, head if kind == "single" else None, docs, 8)
    built = now()
    reader, secondary = reopen(folder, nets, kind)
    end = now()
    require(list(reader.pages) == docs and len(reader.docs.ptr) == len(docs) + 1, "Source mismatch")
    stats = dict(
        category=kind,
        docs=len(docs),
        tokens=len(reader.docs.token),
        index_bytes=size,
        build=built - start,
        reopen=end - built,
        setup=end - start,
    )
    return reader, secondary, stats


def reopen(folder, nets, kind):
    require(kind in CATEGORIES, "Missing index type")
    encoder, network, head = nets
    reader = device.load(folder, (encoder, network, None if kind == "direct" else head))
    data = gather.normalized(np.load(folder / "terms.npy")) if kind == "field" else None
    require((reader.docs.code is None) == (kind == "direct"), "Wrong collection")
    if data is not None:
        require(data.shape == (len(reader.docs.token), 64), "Incomplete secondary code")
    return reader, data


@dataclass
class Search:
    text: list
    ids: np.ndarray
    fields: dict
    code: np.ndarray | None
    ref: np.ndarray | None


def locate(reader, requests, use, parts):
    found = []
    text = []
    for start in range(0, len(requests), BLOCK):
        t = clock()
        q, ids, score = reader.retrieve(requests[start : start + BLOCK], use)
        text.extend(q.ids(i) for i in range(len(ids)))
        parts["retrieval"] += clock() - t
        if use:
            t = clock()
            pointers, _ = aperture.predict(reader.head, q, reader.docs, ids)
            y = observation(visible(q, reader.docs, ids, score, pointers))
            found.append((ids, y, np.asarray(q.code), q.ref))
            parts["locator"] += clock() - t
        else:
            found.append((ids, dict(prior=score, question=q.length), None, None))
    ids, fields, code, ref = zip(*found, strict=True)
    y = {k: np.concatenate([x[k] for x in fields]) for k in fields[0]}
    return Search(
        text,
        np.concatenate(ids),
        y,
        np.concatenate(code) if use else None,
        np.concatenate(ref) if use else None,
    )


def estimate(method, reader, secondary, search, models, parts):
    t = clock()
    y = search.fields
    ids = search.ids
    d = reader.docs
    ptr = np.r_[0, np.cumsum(y["question"])]
    words = Streams(np.concatenate(search.text), ptr, d.token, d.ptr, ids).verify(y, d.spans)
    q, g = models["projection"].forward(search.code, True)
    parts["projection"] += clock() - t
    t = clock()
    tokens = gather.Tokens(q, g, ptr, secondary, d.ptr)
    features = tokens.analyze(y, ids, view="field")
    bag = words.features(y, "bag")
    parts["neighborhood"] += clock() - t
    t = clock()
    rich = models["rich"].observe(y, words, features, design(y, bag))
    weak = models["weak"].observe(y, bag, features) if method != "one" else None
    context = Context.make(y, bag, features) if method in (*SCHEDULES, "selective") else None
    parts["prediction"] += clock() - t
    return rich, weak, context, words, tokens


def answers(reader, search, store, delivery):
    a = delivery.choice
    y = search.fields
    out = []
    for i, code in enumerate(a.code):
        j = int(code) // 2
        k = int(search.ids[i, j])
        if code % 2:
            require(bool(store.mask[i] & POWERS[j]), "Missing quoted reply")
            left, right = map(int, store.raw[i, j, :2])
            level = "full"
        elif delivery.stops is not None:
            require(delivery.stops[i] == j, "No proposal delivered at answer location")
            x, z = map(int, delivery.proposal[i, :2])
            left, right = reader.docs.coordinates(k, x, z)
            level = "proposal"
        else:
            left, right = int(y["starts"][i, j]), int(y["ends"][i, j])
            level = "locator"
        s = reader.pages[k]
        require(0 <= left < right <= len(s), "Invalid source interval")
        while left < right and s[left].isspace():
            left += 1
        while right > left and s[right - 1].isspace():
            right -= 1
        require(right > left, "Empty answer")
        out.append(
            lens.Reply(
                s[left:right],
                k,
                left,
                right,
                int(SIZE[store.mask[i]]),
                int(store.total[i]),
                level,
                j + 1,
            )
        )
    return out


@dataclass
class Packet:
    replies: list
    details: dict
    costs: dict
    steps: list


def check_text(reader, replies, ids):
    rows = tags(replies)
    i = np.arange(len(ids))
    require(
        rows.shape == (len(ids), 6)
        and (rows[:, 5] >= 0).all()
        and (rows[:, 5] < 8).all()
        and np.array_equal(ids[i, rows[:, 5]], rows[:, 0]),
        "Misattributed source",
    )
    for item in replies:
        page = reader.pages[item.passage]
        require(
            0 <= item.left < item.right <= len(page)
            and item.answer == page[item.left : item.right]
            and item.answer == item.answer.strip(),
            "Misplaced text",
        )
    return rows


def timed(method, reader, secondary, models, requests, seed):
    """No answer cache is passed between calls. A clock surrounds the entire serving path."""
    require(method in (*FIELD, "eight") and len(requests) > 0, "Unrecognized method")
    n = len(requests)
    parts = defaultdict(float)
    start = now()
    current = locate(reader, requests, method in FIELD, parts)
    ids, y = current.ids, current.fields
    proposals = []

    def paid(i, j):
        t = clock()
        v = device.read(
            reader.model, reader.docs, reader.pages, [current.text[h] for h in i], ids[i, j], j, 32
        )
        parts["reading"] += clock() - t
        return v

    store = Purchases(n, paid)
    if method == "eight":
        choice = exhaustive(y["prior"], store)
        z = Delivery(choice, choice.act)
    else:
        rich, weak, state, words, tokens = estimate(
            method, reader, secondary, current, models, parts
        )

        def quote(i, j, full):
            t = clock()
            require(not proposals and full == (method in SCHEDULES), "Unexpected proposal")
            bank = Source(
                current.code,
                words.question,
                words.qp,
                current.ref,
                np.concatenate((np.asarray(reader.docs.code), secondary.astype("f2")), axis=1),
                words.document,
                words.dp,
                tokens.q,
                tokens.g,
            )
            service = Batch(bank)
            model = models["exchange" if full else "equilibrium"]
            packet, x, stat = service.read(model, np.column_stack((i, ids[i, j])), 64, full)
            proposals.append(stat)
            parts["proposal"] += clock() - t
            return packet, x

        z = decide(method, store, rich, weak, state, quote, models, seed)
    t = clock()
    replies = answers(reader, current, store, z)
    elapsed = now() - start
    parts["format"] += start + elapsed - t
    # Public receipts and audit-only calculations start once all output strings exist.
    store.audit(z.physical)
    verify_trace(store.trace, store.mask)
    a = z.choice
    if method != "eight":
        a.checked(y)
        loc = opening(y)
        require(
            np.array_equal(
                store.total, (full_fees(y) * ((store.mask[:, None] & POWERS) > 0)).sum(1)
            ),
            "Price drift",
        )
    else:
        loc = np.full(ids.shape, -1, int)
    verify_trace(a.act.trace, a.act.mask)
    require(np.all((a.act.mask & store.mask) == a.act.mask), "Unpaid action")
    output = check_text(reader, replies, ids)
    prop = proposals[0] if proposals else {}
    stops = np.full(n, -1, np.int8) if z.stops is None else z.stops.astype(np.int8)
    require(int((stops >= 0).sum()) == prop.get("pairs", 0), "Proposal receipt mismatch")
    details = dict(
        ids=ids.astype("i"),
        order=loc.astype("i1"),
        response=output,
        code=a.code,
        allowed=a.act.trace,
        trace=store.trace,
        stop=stops,
        question=y["question"].astype("i"),
        paid=store.raw.astype("f"),
        quoted=np.zeros((n, 6), "f") if z.proposal is None else z.proposal.astype("f"),
    )
    costs = account(
        parts, elapsed, output, prop, store.rounds, z.rounds, int(SIZE[a.act.mask].sum())
    )
    return Packet(replies, details, costs, store.rounds)


def account(parts, elapsed, output, prop, steps, repairs, agreed):
    calls = int(output[:, 3].sum())
    tokens = int(output[:, 4].sum())
    parts["decisions"] += elapsed - sum(parts.values())
    require(
        set(parts) <= set(CLOCKS)
        and min(parts.values()) >= -1e-8
        and sum(r["count"] for r in steps) == calls
        and sum(r["tokens"] for r in steps) == tokens,
        "Unreconciled bill",
    )
    return dict(
        n=len(output),
        elapsed=elapsed,
        **{k: parts[k] for k in CLOCKS},
        calls=calls,
        tokens=tokens,
        padded=sum(r["padded"] for r in steps),
        batches=sum(r["batches"] for r in steps),
        waves=len(steps),
        agreed=agreed,
        repairs=repairs,
        proposals=prop.get("pairs", 0),
        proposed_tokens=prop.get("tokens", 0),
        proposal_pad=prop.get("padded", 0),
        infer=prop.get("forward", 0.0),
        decode=prop.get("decode", 0.0),
        peak=int(mx.get_peak_memory()),
    )


def previous(service, requests):
    """Use the original 320-token procedure in 128-request blocks without changing its decisions."""
    from .net import PROMPT
    from .opportunity import fees
    from .queue_budget import fees as pad

    parts = defaultdict(float)
    names = {
        "retrieve": "retrieval",
        "pointer": "locator",
        "packing": "reading",
        "reader": "reading",
        "prediction": "prediction",
        "decision": "decisions",
        "format": "format",
    }
    records = []
    saved = []
    start = last = now()

    def tick(label):
        nonlocal last
        t = clock()
        parts[names[label]] += t - last
        last = t

    for offset in range(0, len(requests), BLOCK):
        replies, bill = service.read(requests[offset : offset + BLOCK], tick)
        saved.extend(replies)
        records.append((*service.latest, bill))
    elapsed = now() - start

    # Reconstruct the widths, sequence, mask and actual token bill independently of the policy.
    reader = service.base
    tok = reader.encoder.t
    prefix = len(tok.encode(PROMPT).ids)
    lengths = np.array(
        [len(row.ids) - prefix for row in tok.encode_batch([PROMPT + q for q in requests])], "i"
    )
    ids = np.concatenate([v[0] for v in records]).astype("i")
    loc = np.concatenate([v[1].order for v in records]).astype("i1")
    validate_lists(ids, loc)
    output = check_text(reader, saved, ids)
    trace = np.zeros(len(ids), np.uint32)
    width = np.zeros(len(ids), np.int8)
    steps = []
    span = reader.docs.length
    for block, (selected, a, bill) in enumerate(records):
        start_i = block * BLOCK
        group = slice(start_i, start_i + len(selected))
        n = len(selected)
        width[group] = a.opening
        cost = fees(span[selected], lengths[group])
        who = np.arange(n)
        front = a.order[:, 0]
        visited = np.zeros(n, int)
        tokens = np.zeros(n, int)
        recent = []
        for i, j, w in (
            (who[a.opening > 0], front[a.opening > 0], a.opening[a.opening > 0]),
            (*np.nonzero(a.second), np.full(int(a.second.sum()), 4, int)),
        ):
            if not len(i):
                continue
            before = visited[i]
            offset = np.arange(len(i)) - np.maximum.accumulate(
                np.where(np.r_[True, i[1:] != i[:-1]], np.arange(len(i)), 0)
            )
            ranks = before + offset
            require(ranks.max() < 8, "Unrepresentable repeated visit")
            np.bitwise_or.at(
                trace, start_i + i, (j.astype(np.uint32) + 1) << (4 * ranks.astype(np.uint32))
            )
            p = cost[i, j, w - 1]
            np.add.at(visited, i, 1)
            np.add.at(tokens, i, p)
            batches, padded = pad(p)
            row = dict(
                step=len(steps) + 1,
                count=len(i),
                tokens=int(p.sum()),
                batches=batches,
                padded=padded,
            )
            steps.append(row)
            recent.append(row)
        require(
            len(recent) == bill["waves"]
            and bill["pairs"] == visited.sum()
            and bill["raw"] == tokens.sum()
            and bill["padded"] == sum(r["padded"] for r in recent)
            and np.array_equal(output[group, 3], visited)
            and np.array_equal(output[group, 4], tokens),
            "Changed historical payment",
        )
    code = (2 * output[:, 5] + (np.concatenate([v[1].answer.paid for v in records]) > 0)).astype(
        np.uint8
    )
    details = dict(
        ids=ids,
        order=loc,
        response=output,
        code=code,
        trace=trace,
        allowed=trace,
        question=lengths,
        stop=np.full(len(ids), -1, np.int8),
        width=width,
    )
    costs = account(parts, elapsed, output, {}, steps, 0, int(output[:, 3].sum()))
    return Packet(saved, details, costs, steps)
