"""Two-turn execution with a shared first bill and an explicit price for persisting an answer."""

from dataclasses import replace
from itertools import batched
from time import perf_counter

from .fact_lists import deliver
from .fact_live import nominate, prior, wire
from .fact_read import Request
from .fact_time import expand
from .follow import Saved, compare, leaf
from .intent_live import compile_all, lookup, mode, query
from .twowiki import content_id, separated


def select(original, edited, eligible, count):
    """Deduplicate by normalized wording, never by answer or success."""
    if count <= 0 or len(original) != len(edited) or len(edited) != len(eligible):
        raise ValueError("Check pair counts")
    old = list(map(content_id, original))
    new = list(map(content_id, edited))
    available = {*old}
    first = set()
    indices = []
    for i in sorted(range(len(new)), key=lambda j: (new[j], old[j])):
        if not eligible[i] or new[i] in available or old[i] in first:
            continue
        first.add(old[i])
        available.add(new[i])
        indices.append(i)
        if len(indices) == count:
            return indices
    raise ValueError("Insufficient independent question strings")


def initial(reader, items, batch):
    """Keep the original reader's first call and serialization separate from storing state."""
    start = perf_counter()
    answers = []
    groups = []
    for block in batched(items, batch):
        problems = [separated(x)[0] for x in block]
        frames, selected, _ = reader.router.choose(problems)
        menus = [nominate(q, titles) for q, titles in zip(problems, selected, strict=True)]
        if reader.config.method == "many":
            data = reader.many(menus, frames)
        elif reader.config.method == "one":
            data = reader.one(menus, frames)
        else:
            raise ValueError("Unsupported method")
        answers.extend(wire(r) for r in data)
        groups.extend(zip(problems, data, strict=True))
    middle = perf_counter()
    state = [Saved.from_answer(q, r[:5]).encode() for q, r in groups]
    return answers, state, middle - start, perf_counter() - middle


def scarce(reader, qs, instructions):
    """Bind the same new operation using a one-peak-per-property reader."""
    if len(qs) != len(instructions):
        raise ValueError("Unpaired instruction")
    out = [None] * len(qs)
    multi = [i for i, d in enumerate(instructions) if not d.leaf]
    work = []
    if multi:
        changed = [replace(qs[i], question=instructions[i].lookup) for i in multi]
        frames, titles, _ = reader.router.choose(changed)
        for i, f, selected in zip(multi, frames, titles, strict=True):
            parts = expand(f, Request.from_question(nominate(qs[i], selected), f))
            work.append((i, f, parts))
    for i, d in enumerate(instructions):
        if d.leaf:
            f = d.frame
            parts = Request.from_question(nominate(qs[i], f.named), f)
            if len(parts) != 1:
                raise ValueError("Need one subject")
            work.append((i, f, parts))
    jobs = []
    stored = []
    for _i, _f, parts in work:
        prior_quotes = [prior(a, reader.registry) for a in parts]
        stored.append(prior_quotes)
        jobs.extend(a for a, slot in zip(parts, prior_quotes, strict=True) if slot is None)
    lookup_ = iter(reader.writer.quote(jobs) if jobs else ())
    for (i, frame, parts), slots in zip(work, stored, strict=True):
        quotes = [slot or next(lookup_) for slot in slots]
        d = instructions[i]
        if d.leaf:
            out[i] = leaf(parts[0].name, parts[0].role, quotes[0])
        else:
            selected = [(v,) if v else () for v in quotes]
            current = deliver(frame, parts, selected, reader.dictionary, reader.registry)[:5]
            if mode(d).compare:
                v = compare(d, qs[i], current, reader.dictionary, reader.registry)
                current = v or current
            out[i] = current
    if next(lookup_, False) is not False or any(t is None for t in out):
        raise ValueError("Quote accounting failed")
    return out


def answer(reader, qs, instructions, memory, policy):
    if reader.config.method == "many":
        return query(reader, qs, instructions, memory, policy)
    if reader.config.method != "one":
        raise ValueError("Unknown answering method")
    if policy == "fresh":
        return scarce(reader, qs, instructions), [False] * len(qs)
    paid = [
        lookup(reader, q, d, state, policy)
        for q, d, state in zip(qs, instructions, memory, strict=True)
    ]
    hit = [v is not None for v in paid]
    missing = [i for i, v in enumerate(hit) if not v]
    if missing:
        rest = scarce(reader, [qs[i] for i in missing], [instructions[i] for i in missing])
        for i, v in zip(missing, rest, strict=True):
            paid[i] = v
    return paid, hit


def follow(reader, items, encoded, policy, batch):
    """No old question or proof for a fresh read. A saved source index may be present."""
    if policy not in ("fresh", "single", "reuse"):
        raise ValueError("Unknown second service")
    if policy == "fresh" and encoded is not None:
        raise ValueError("Fresh operation received prior answers")
    if policy != "fresh" and (encoded is None or len(items) != len(encoded)):
        raise ValueError("Check prior state")
    start = perf_counter()
    answers = []
    paid = []
    pos = 0
    for block in batched(items, batch):
        problems = [separated(x)[0] for x in block]
        instructions = compile_all(reader, problems)
        prior_answers = (
            None
            if encoded is None
            else [Saved.decode(data) for data in encoded[pos : pos + len(block)]]
        )
        rows, hits = answer(reader, problems, instructions, prior_answers, policy)
        answers.extend(wire(r) for r in rows)
        paid.extend(hits)
        pos += len(block)
    if len(answers) != len(items) or len(paid) != len(items):
        raise ArithmeticError("Dropped second request")
    return answers, paid, perf_counter() - start
