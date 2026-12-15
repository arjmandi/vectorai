"""A signed-off response consists of words, exact quotations, support and relations."""

from .fact_answer import Plan, compare, statements


def support(parts, quotes):
    return tuple(sorted((a.name, q[0] if q else 0) for a, q in zip(parts, quotes, strict=True)))


def claims(parts, quotes):
    values = []
    loc = []
    for a, q in zip(parts, quotes, strict=True):
        if q is None:
            continue
        j, x, y, v = q
        if not (0 <= j < len(a.lines) and 0 <= x < y <= len(a.lines[j]) and a.lines[j][x:y] == v):
            raise ValueError("Check source")
        values.append((a.name, a.role, v))
        loc.append((a.name, j, x, y, v))
    return tuple(loc), tuple(values)


def output(f, parts, quotes, dictionary, history=None, display=None, pay=None, original=False):
    plan = Plan.resolve(f, parts, quotes, history)
    answer = plan.apply(parts, quotes, dictionary)
    spans, labels = claims(parts, quotes)
    if original:
        labels = statements(parts, quotes, dictionary)
    evidence = support(parts, quotes) if display is None else tuple(sorted(display))
    return (answer, spans, evidence, labels, plan.rule, pay or {})


def integrated(f, parts, quotes, dictionary, history, field, stored=None, **options):
    plan = Plan.resolve(f, parts, quotes, history)
    answer, stat, values = compare(field, parts, quotes, plan, dictionary, stored, **options)
    spans, labels = claims(parts, values)
    report = dict(
        active=int(stat is not None),
        visits=stat.visited if stat else 0,
        candidates=stat.total if stat else 0,
        rounds=stat.rounds if stat else 0,
        exposed=stat.exposed if stat else 0.0,
        matches=int(answer == plan.apply(parts, values, dictionary)),
    )
    return (answer, spans, support(parts, values), labels, plan.rule, report)


def substitute(a, b, mask):
    if not 0 <= mask < 1 << len(a):
        raise ValueError("Mask outside article range")
    return tuple(y if mask >> i & 1 else x for i, (x, y) in enumerate(zip(a, b, strict=True)))
