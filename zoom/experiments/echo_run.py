"""Every follow-up is paired only with its original first reply. No target fields."""

import hashlib
import io
import sys
from itertools import batched
from time import perf_counter

import numpy as np
import orjson
import torch
import zstandard as zstd

from src.absence_basis import BGE
from src.alter import DIR, verify
from src.echo import SCHEDULES, Event, edit, status
from src.fact_live import detail, wire
from src.follow import Saved, locations, views
from src.intent_live import compile_all, lookup, query

from .alter_run import CONFIG, stream
from .common import write
from .echo_input import MODEL, ROOT, problems
from .fact_session import assets, reset


def file(name):
    return DIR / f"echo-{name}.jsonl.zst"


def load(name):
    with io.BufferedReader(zstd.open(file(name), "rb")) as z:
        for line in z:
            yield orjson.loads(line)


def record(name, events):
    dest = file(name)
    tmp = dest.with_suffix(".temporary.zst")
    digest = hashlib.sha256()
    start = perf_counter()
    n = 0
    with zstd.open(tmp, "wb") as saved:
        for item in events:
            x = orjson.dumps(item) + b"\n"
            digest.update(x)
            saved.write(x)
            n += 1
            if n % 512 == 0:
                print(name, n, round(perf_counter() - start, 3), flush=True)
    if n != 3690:
        raise ArithmeticError("Unexpected count")
    tmp.replace(dest)
    row = dict(method=name, n=n, seconds=perf_counter() - start, sha256=digest.hexdigest())
    write(f"echo_{name}_run", [row])
    print(row, flush=True)


class Quora:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        verify(ROOT / "model.safetensors", MODEL)
        self.t = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
        self.net = AutoModelForSequenceClassification.from_pretrained(
            ROOT,
            local_files_only=True,
            use_safetensors=True,
        ).eval()

    @torch.inference_mode()
    def __call__(self, a, b):
        inputs = self.t(a, b, padding=True, truncation=False, return_tensors="pt")
        if inputs["input_ids"].shape[1] > 512:
            raise ValueError("Unexpectedly long pair")
        return torch.sigmoid(self.net(**inputs).logits.flatten()).numpy()


def similarities(examples):
    quick = Quora()
    embed = BGE().initial()
    for chunk in batched(examples, 32):
        a, b = [t[-2].question for t in chunk], [t[-1].question for t in chunk]
        vv = quick(a, b)
        uu = (embed.queries(a) * embed.queries(b)).sum(dim=1).numpy()
        if not (np.isfinite(vv).all() and np.isfinite(uu).all()):
            raise ValueError("Nonfinite similarity")
        for (k, *_), x, y, u, v in zip(chunk, a, b, uu, vv, strict=True):
            yield k.hex(), dict(character=edit(x, y), bge=float(u), quora=float(v))


def evaluate(reader, first, second, paid, metrics):
    # The answer alternatives exist only for evaluation. All policies are chosen
    # without reading the correctness of any alternative.
    before, after = compile_all(reader, first), compile_all(reader, second)
    immediate, _ = query(reader, second, after)
    for q, h, p, a, b, now in zip(second, paid, metrics, before, after, immediate, strict=True):
        tag = status(q, h, a, b)
        projection = None if tag == "absent" else lookup(reader, q, b, h)
        options = Event(tuple(now), projection, tag)
        emitted = {}
        for label in SCHEDULES:
            action, reply = options.choose(h, label, p)
            if action not in emitted:
                locations(reply, views(q))
                detail(q, wire(reply), 2)
                emitted[action] = reply
        yield tag, b.source, projection is not None, emitted


def systems(arm, examples):
    reset()
    model, _ = assets("apr", CONFIG[arm], 1)
    first_outputs = list(stream("clean", arm))
    queue = list(zip(examples, load("scores"), strict=True))
    for chunk in batched(queue, 128):
        originals, current, previous, numeric, keys = [], [], [], [], []
        for (k, _j, i, _kind, old, after), (code, s) in chunk:
            if k.hex() != code:
                raise ArithmeticError("Pair order")
            originals.append(old)
            current.append(after)
            previous.append(Saved.from_answer(old, first_outputs[i]))
            numeric.append(s)
            keys.append(code)
        for key, line in zip(
            keys, evaluate(model, originals, current, previous, numeric), strict=True
        ):
            yield (key, *line)


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = problems()
    for label in sys.argv[1:]:
        if label == "scores":
            record(label, similarities(data))
        elif label in ("flow", "local"):
            record(label, systems(label, data))
        else:
            raise ValueError(label)
