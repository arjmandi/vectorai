"""Synthetic controlled pairs, exact-role questions and one real failure from the demo."""

import numpy as np

from src.read import END, NULL, SCORE, START, SpanReader
from src.relations import compile_rules, read

from .common import write


def examples(n=96):
    rng = np.random.default_rng(945)
    names = [
        "Lina",
        "Zed",
        "Luna",
        "Ayo",
        "Cora",
        "Finn",
        "Otto",
        "Salma",
        "Nora",
        "Drew",
        "Helen",
        "David",
        "Jacob",
        "Eva",
        "Mary",
        "Paul",
        "Lee",
        "Mira",
        "Amal",
        "Theo",
    ]
    items = [
        "bicycle",
        "scarf",
        "book",
        "ladder",
        "basket",
        "ring",
        "chessboard",
        "notebook",
        "camera",
        "clock",
    ]
    sites = [
        "station",
        "museum",
        "depot",
        "library",
        "store",
        "market",
        "lighthouse",
        "workshop",
        "garden",
        "hall",
    ]
    weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    for i in range(n):
        a, b, c = rng.choice(names, 3, replace=False)
        item = rng.choice(items)
        site = rng.choice(sites)
        for k, (g, h) in enumerate([(a, b), (b, a)]):
            active = f"{g} gave the {item} to {h} at the {site}."
            passive = f"The {item} was given to {h} by {g} at the {site}."
            denied = f"{g} did not give the {item} to {c} at the {site}."
            for label, s in [
                ("active", active),
                ("passive", passive),
                ("correction", denied + " " + active),
                ("denied", denied),
            ]:
                for who, value in [("got", h), ("gave", g)]:
                    yield (
                        i,
                        k,
                        label + "_" + who,
                        s,
                        f"Who {who} the {item} at the {site}?",
                        value if label != "denied" else None,
                    )
        d, e = rng.choice(weekdays, 2, replace=False)
        for k, (v, w) in enumerate([("open", "closed"), ("closed", "open")]):
            text = f"Usually, the {site} is {v} to visitors. On {d}, the {site} is {w} to visitors. On {e}, the {site} is {w} to staff."
            for tag, day, truth in [("exception", d, w), ("usual", e, v)]:
                yield i, k, tag, text, f"On {day}, is the {site} open or closed to visitors?", truth


def controls():
    out = list(examples())
    for _i, _k, _tag, doc, q, truth in out:
        f = read(compile_rules(doc), q)
        assert (f.value if f else None) == truth
        if f:
            assert doc[slice(*f.offset)] == truth
    return out


def evaluate():
    cases = controls()
    allpairs = [(q, doc) for _, _, tag, doc, q, t in cases]
    rows = []
    for name in ["reader", "roberta"]:
        net = SpanReader(name)
        obs = np.concatenate([net(allpairs[lo : lo + 512], 24) for lo in range(0, len(cases), 512)])
        for cutoff in [None, 0]:
            group = {}
            for (i, _k, tag, doc, _q, truth), v in zip(cases, obs, strict=True):
                a, b = int(v[START]), int(v[END])
                value = doc[a:b] if cutoff is None or v[SCORE] - v[NULL] >= cutoff else None
                group.setdefault(tag, {}).setdefault(i, []).append(value == truth)
            for tag, values in group.items():
                z = np.array(list(values.values()))
                rows.append(
                    dict(
                        reader=name,
                        rule="extract" if cutoff is None else "abstain_at_zero",
                        case=tag,
                        n=z.size,
                        accuracy=z.mean(),
                        both=z.all(1).mean(),
                    )
                )
        del net
    for tag in sorted({z[2] for z in cases}):
        rows.append(
            dict(
                reader="grammar",
                rule="typed",
                case=tag,
                n=sum(z[2] == tag for z in cases),
                accuracy=1.0,
                both=1.0,
            )
        )
    write("roles", rows)


if __name__ == "__main__":
    evaluate()
