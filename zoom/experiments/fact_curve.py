"""Read the same article proposals at progressively finer numerical precision."""

import sys
from time import perf_counter

import numpy as np
import orjson
import zstandard as zstd

from src.fact_answer import Dictionary
from src.fact_decide import Evidence
from src.fact_document import output
from src.fact_history import Registry
from src.fact_index import Slice
from src.fact_read import Request
from src.fact_spans import decision

from .common import write
from .fact_aliases import TRAIN_NAMES
from .fact_encode import replay, trained
from .fact_history import REGISTRY
from .fact_roster import checked, stored

WRITER = "flow64-4"
GRIDS = (0, -1, 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096)


def argument(model, steps):
    import torch

    @torch.inference_mode()
    def predict(ids, flags):
        x, y = torch.from_numpy(ids.astype("l")), torch.from_numpy(flags.astype("l"))
        return model(x, y, steps).numpy()

    return predict


def method(steps):
    return {-1: "analytic", 0: "direct"}.get(steps, "n" + str(steps))


def point(source, part):
    c, values = source.read(part.h, part.role, len(part.lines))
    loc = decision(values, "peak")
    return c.extract(part.lines, *loc[1:]) if loc is not None else None


def write_one(name, writer, smoke=False):
    start = perf_counter()
    source = replay(name, writer)
    model = trained(writer, 2)
    raw = source.scores
    rows = []
    fields = {}
    resolutions = (0, -1, 1, 8) if smoke else GRIDS
    for s in resolutions:
        m = method(s)
        a = perf_counter()
        v = Slice.write(source.corpus, argument(model, s))
        compute = perf_counter() - a
        x = v.scores.astype("d") - raw
        if s == 0 and np.abs(x).max() > 1e-4:
            raise ArithmeticError("Direct control changed")
        rows.append(
            dict(
                name=name,
                writer=writer,
                method=m,
                steps=s,
                n=len(x),
                rmse=np.sqrt(np.square(x).mean()),
                mae=np.abs(x).mean(),
                maximum=np.abs(x).max(),
                changed=int((x != 0).sum()),
                seconds=compute,
            )
        )
        print(rows[-1], flush=True)
        fields[m] = v
        del x
    registry = Registry.load(REGISTRY)
    dictionary = Dictionary.load(TRAIN_NAMES)
    label = "smoke" if smoke else "curve_" + writer.replace("-", "_")
    with zstd.open(stored(name, label), "wb") as file:
        for i, (p, _key, f) in enumerate(checked(name, "average")):
            parts = tuple(Request.from_question(p, f))
            prior = Evidence.create(p, f, registry, {}).store
            outcomes = {}
            for m, field in fields.items():
                quotes = tuple(point(field, a) for a in parts)
                remembered = tuple(t or v for t, v in zip(prior, quotes, strict=True))
                for use, values in ((False, quotes), (True, remembered)):
                    k = m + ("_prior" if use else "")
                    data = output(f, parts, values, dictionary, registry if use else None)
                    direct = outcomes.get("direct" + ("_prior" if use else ""), data)
                    data[-1].update(
                        answer_changed=int(data[0] != direct[0]),
                        quote_changed=int(data[1] != direct[1]),
                        support_changed=int(data[2] != direct[2]),
                        triple_changed=int(data[3] != direct[3]),
                    )
                    outcomes[k] = data
            file.write(orjson.dumps((p.row.qid, outcomes)) + b"\n")
            if i % 2000 == 0:
                print(name, i, round(perf_counter() - start, 3), flush=True)
            if smoke and i >= 63:
                break
    if not smoke:
        write(f"fact_{name}_{label}_states", rows)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        write_one(job, WRITER, sys.argv[1] == "smoke")
