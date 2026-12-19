"""Independent requests and follow-up requests share exactly the same front end."""

from dataclasses import replace

from .fact_edges import dispatch, inputs, plans
from .fact_labels import title_score
from .fact_live import nominate, prior
from .fact_read import Location, Request
from .follow import auxiliary_frame, compare, leaf, recall, views
from .follow_query import compile_query
from .two_reader import infer


def target(reader, questions, queries):
    # This control can propose the target's title but never treats it as an observed span.
    if not questions:
        return []
    router = reader.router
    graph = [
        inputs(q, auxiliary_frame(d), reader.registry)
        for q, d in zip(questions, queries, strict=True)
    ]
    batches = plans(router.reader, graph)
    x = infer(router.linker, [info[0] for info in batches])
    names = []
    for q, d, g, s, (_, a, b) in zip(questions, queries, graph, x, batches, strict=True):
        titles = tuple(views(q))
        ids = dispatch(g.path, s, a, b, "average")
        other = [titles[j] for j in ids if titles[j] not in d.frame.named]
        names.append(other[0] if len(other) == 1 else "")
    return names


def roots(reader, questions, queries, controls=False):
    """For a one-edge request the downstream object is exactly the stopping point."""
    jobs = []
    fixed = []
    for q, query in zip(questions, queries, strict=True):
        f = query.frame
        (request,) = Request.from_question(nominate(q, f.named), f)
        jobs.append(request)
        fixed.append(prior(request, reader.registry))
    if not jobs:
        return [], []
    todo = [p for p, v in zip(jobs, fixed, strict=True) if controls or not v]
    if todo:
        reader.writer.write(todo)
    graph = target(reader, questions, queries) if controls else [""] * len(jobs)
    answers = []
    info = []
    for p, saved, name in zip(jobs, fixed, graph, strict=True):
        direct = Location.fetch(reader.writer, p).top("peak") if controls or not saved else None
        quote = saved or direct
        item = leaf(p.name, p.role, quote)
        answers.append(item)
        if controls:
            raw = item[0]
            text = reader.dictionary.subject(name, "father") if name else ""
            alt = (text or name) if title_score(name, raw) >= 7 else raw
            info.append(
                dict(
                    raw=direct[3] if direct else "",
                    title=name,
                    preferred=text,
                    matched=alt,
                    prior=int(bool(saved)),
                )
            )
    return answers, info


def programs(reader, questions):
    return [compile_query(q.question, views(q), reader.router.forms) for q in questions]


def fresh(reader, questions, queries, controls=False):
    if len(questions) != len(queries):
        raise ValueError("Check number of requests")
    out = [None] * len(queries)
    controls_at = [None] * len(queries)
    simple = [i for i, d in enumerate(queries) if d.leaf]
    multi = [i for i, d in enumerate(queries) if not d.leaf]
    if simple:
        values, aux = roots(
            reader, [questions[i] for i in simple], [queries[i] for i in simple], controls
        )
        for j, i in enumerate(simple):
            out[i] = values[j]
            if controls:
                controls_at[i] = aux[j]
    if multi:
        changed = [replace(questions[i], question=queries[i].lookup) for i in multi]
        frames, titles, _ = reader.router.choose(changed)
        panels = [nominate(questions[i], t) for i, t in zip(multi, titles, strict=True)]
        values = reader.many(panels, frames)
        for i, v in zip(multi, values, strict=True):
            current = v[:5]
            if queries[i].compare:
                new = compare(queries[i], questions[i], current, reader.dictionary, reader.registry)
                current = new or current
            out[i] = current
    return out, controls_at


def reuse(reader, questions, queries, paid, single=False):
    return [
        recall(q, h, old, reader.dictionary, reader.registry, single)
        for q, h, old in zip(questions, queries, paid, strict=True)
    ]


def settle(reader, questions, queries, bound):
    """Only unsatisfied requests are ever sent to the contextual writer."""
    if len(bound) != len(queries) or len(questions) != len(queries):
        raise ValueError("Check request order")
    output = list(bound)
    missing = [i for i, v in enumerate(bound) if not v]
    if missing:
        fallback, _ = fresh(reader, [questions[i] for i in missing], [queries[i] for i in missing])
        for i, v in zip(missing, fallback, strict=True):
            output[i] = v
    return output
