"""Explore the effect of binding a claimed quotation to its independently calibrated evidence."""

import sys
from itertools import batched
from time import perf_counter

import orjson
import zstandard as zstd

from src.fact_answer import Dictionary
from src.fact_decide import Evidence, marks
from src.fact_history import Registry

from .fact_aliases import TRAIN_NAMES
from .fact_encode import replay
from .fact_evaluate import summarize
from .fact_history import REGISTRY
from .fact_roster import checked, stored
from .fact_stack import label, lexicon, specs
from .two_load import load
from .two_titles import get


def shared(release, layers):
    reader = load(release, policy="full")[0]
    vocab = lexicon()
    models = {"combo": reader.learned["combo"]}
    models.update({m: get(label(release, m)) for m in layers})
    columns = {name: specs(name) for name in layers}
    return reader, vocab, models, columns


def prepare(name, writer, layers):
    result = {}
    for m in [writer, *[k for group in layers for k in specs(group)]]:
        if m not in result:
            result[m] = replay(name, m, next(iter(result.values())).corpus if result else None)
    return result


def gather(batch, readers, fields, history):
    panels = [p for p, frame in batch]
    combined = [Evidence.create(p, frame, history, fields) for p, frame in batch]
    reader, vocab, models, components = readers
    logits = marks(reader, panels, combined, history, vocab, models, components)
    return combined, logits


def typed(name, writer, layers):
    release, use = name.split("_")
    if use not in ("probe", "control"):
        raise ValueError("This is a training diagnostic")
    job = "bind_" + writer.replace("-", "_")
    start = perf_counter()
    readers = shared(release, layers)
    fields = prepare(name, writer, layers)
    history = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    dest = stored(name, job)
    with zstd.open(dest, "wb") as save:
        for i, group in enumerate(batched(checked(name, "average"), 128)):
            batch = [(p, frame) for p, _target, frame in group]
            combined, logits = gather(batch, readers, fields, history)
            for k, ((p, f), data) in enumerate(zip(batch, combined, strict=True)):
                choices = {}
                for source in ("combo", *layers):
                    scores = logits[source][k]
                    for view in ("independent", "anchor", "expand"):
                        quotes, display = data.select(writer, scores, view)
                        response = data.respond(f, quotes, display, dictionary, history)
                        choices[source + "_" + view] = (*response, {})
                for rule in ("peak", "joint"):
                    for memory in (False, True):
                        quotes = data.peak(writer, memory, rule)
                        display = frozenset(
                            (a.name, x[0] if x else 0)
                            for a, x in zip(data.parts, quotes, strict=True)
                        )
                        response = data.respond(
                            f, quotes, display, dictionary, history if memory else None
                        )
                        choices[rule + ("_mem" if memory else "")] = (*response, {})
                for key in (-1.0, 0.0, 0.5, 1.5, 2.0, 4.0, 1000.0):
                    quotes, display = data.select(writer, logits[layers[-1]][k], "anchor", key)
                    response = data.respond(f, quotes, display, dictionary, history)
                    choices[f"cut_{key:.1f}"] = (*response, {})
                save.write(orjson.dumps((p.row.qid, choices)) + b"\n")
            if i % 16 == 0:
                print(name, i, round(perf_counter() - start, 3), flush=True)
    summarize(name, job)


if __name__ == "__main__":
    typed(sys.argv[1], sys.argv[2], sys.argv[3:])
