"""Learn and test additional property values, with the original support reader fixed."""

import sys
from array import array
from collections import Counter
from itertools import batched
from time import perf_counter

import numpy as np
import orjson
import zstandard as zstd

from src.fact_answer import Dictionary
from src.fact_history import Registry
from src.fact_labels import match_triples
from src.fact_lists import deliver, fields, scores
from src.fact_queries import Frame
from src.two_scoring import surface

from .common import write
from .fact_aliases import TRAIN_NAMES
from .fact_encode import replay
from .fact_evaluate import summarize
from .fact_history import REGISTRY
from .fact_more import retrieve
from .fact_roster import checked, panel, stored, stream
from .fact_stack import lexicon
from .fact_targets import references
from .two_titles import get, train


def label(release, writer):
    return f"fields-{release}-{writer}"


def prepare(name, writer):
    return replay(name, writer), retrieve(name, writer), Registry.load(REGISTRY), lexicon()


def fit(release, writer, smoke=False):
    name = release + "_stack"
    sources = prepare(name, writer)
    stats = Counter()
    begin = perf_counter()
    x = array("f")
    y = array("B")
    dim = None
    for (q, key, triples), (h, spec, selected) in zip(
        references(release), stream(name, "reads"), strict=True
    ):
        if q.qid != h or set(selected["given"]) != {t for t, i in key}:
            raise ValueError("Check training labels")
        p = panel(q, selected["given"])
        spec["named"] = tuple(spec["named"])
        f = Frame(**spec)
        gold = match_triples(surface(q), key, triples)[0]
        group = fields(p, f, *sources)
        stats.update(questions=1, slots=len(group))
        for field in group:
            supplied = gold.get((field.part.name, field.part.role), ())
            flags = [int(slot[:3] in supplied) for slot in field.choices]
            stats.update(
                known=int(bool(field.prior)),
                multiple=int(field.plural),
                labeled=int(bool(supplied)),
                covered=int(any(flags)),
                candidates=len(flags),
                positives=sum(flags),
            )
            if not field.choices:
                continue
            if dim is None:
                dim = field.rows.shape[1]
            if field.rows.shape != (len(flags), dim) or not np.isfinite(field.rows).all():
                raise ValueError("Check list features")
            x.frombytes(field.rows.tobytes())
            y.extend(flags)
        if stats["questions"] % 2000 == 0:
            print(stats["questions"], len(y), round(perf_counter() - begin, 3), flush=True)
        if smoke and stats["questions"] >= 64:
            break
    X = np.asfortranarray(np.frombuffer(x, "f").reshape(-1, dim))
    Y = np.frombuffer(y, "u1")
    del x
    print(name, X.shape, stats, round(perf_counter() - begin, 3), flush=True)
    if smoke:
        return
    rec = train(X, Y, label(release, writer), 260, 6, 0.12, 295614)
    model = get(label(release, writer))
    if not 0 <= model.predict_proba(X[:1])[0, 1] <= 1:
        raise ArithmeticError("Unusable weights")
    if rec["positives"] != stats["positives"]:
        raise ArithmeticError("Inconsistent positive count")
    row = dict(release=release, writer=writer, **(rec | stats), total=perf_counter() - begin)
    print(row, flush=True)
    write(f"fact_{release}_{writer.replace('-', '_')}_lists_fit", [row])


def measure(name, writer):
    release, use = name.split("_")
    if use != "probe":
        raise ValueError("Practice partition only")
    tic = perf_counter()
    sources = prepare(name, writer)
    history = sources[2]
    dictionary = Dictionary.load(TRAIN_NAMES)
    model = get(label(release, writer))
    target = "sets_" + writer.replace("-", "_")
    with zstd.open(stored(name, target), "wb") as save:
        for i, batch in enumerate(batched(checked(name, "average"), 128)):
            groups = [fields(p, f, *sources) for p, _key, f in batch]
            raw = scores(model, groups)
            for (p, _key, f), g, logits in zip(batch, groups, raw, strict=True):
                out = {}
                parts = [v.part for v in g]
                first = tuple((a.prior or a.choices[0],) if a.choices else () for a in g)
                out["first"] = deliver(f, parts, first, dictionary, history)
                for key, cut, k, keep in [
                    ("single", 1.01, 16, False),
                    ("set20", 0.20, 16, False),
                    ("set35", 0.35, 16, False),
                    ("set50", 0.50, 16, False),
                    ("set65", 0.65, 16, False),
                    ("set80", 0.8, 16, False),
                    ("fixed", 0.50, 16, True),
                    ("limited", 0.50, 4, True),
                ]:
                    quotes = tuple(
                        slot.choose(est, dictionary, cut, k, keep)
                        for slot, est in zip(g, logits, strict=True)
                    )
                    out[key] = deliver(f, parts, quotes, dictionary, history)
                save.write(orjson.dumps((p.row.qid, out)) + b"\n")
            if i % 10 == 0:
                print(name, i, round(perf_counter() - tic, 3), flush=True)
    summarize(name, target)


if __name__ == "__main__":
    task = sys.argv[1]
    if task not in ("fit", "probe", "smoke"):
        raise ValueError("Check task")
    for edition in sys.argv[3:]:
        if task == "probe":
            measure(edition + "_probe", sys.argv[2])
        else:
            fit(edition, sys.argv[2], task == "smoke")
