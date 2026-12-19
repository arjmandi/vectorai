"""Fresh, independently timed book services. Prices are opened from a saved plan."""

import argparse
import gc
import json
import pickle
import tempfile
from fractions import Fraction
from time import perf_counter as clock

import numpy as np
import orjson
import pandas as pd
import torch
from catboost import CatBoostClassifier
from safetensors import safe_open
from sentence_transformers import MultiVectorEncoder

from src.data import CACHE, OUT, RESULTS
from src.native import extension
from src.price_path import quantize
from src.shelf import METHODS, PARTS, POLICIES, Lexicon, Reader, Store, Text, precise

from .common import write
from .guide_language import CHOICE, panel
from .hop_data import titles
from .hop_encode import array
from .literary_bert import PREFIX, Encoder
from .price_access import conditional
from .volume_data import full, gold

ALTER = tuple(Fraction(t, 16) for t in range(17))


def size(folder):
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


class System:
    def __init__(self):
        cfg = json.loads(CHOICE.read_text())
        self.learner = cfg["learner"]
        self.cap = float(cfg["preferred"][1:])
        self.times = []
        self.models = []
        for model in ["base", self.learner]:
            path = OUT / f"guide-{model}.cbm"
            t = clock()
            self.models.append(CatBoostClassifier().load_model(str(path)))
            self.times.append(dict(model=model, seconds=clock() - t, bytes=path.stat().st_size))
        t = clock()
        self.dense = Encoder()
        self.times.append(dict(model="bge", seconds=clock() - t, bytes=size(CACHE / "bge")))
        t = clock()
        self.multi = MultiVectorEncoder(str(CACHE / "colbert"), device="cpu", local_files_only=True)
        self.times.append(dict(model="colbert", seconds=clock() - t, bytes=size(CACHE / "colbert")))
        # The base BERT loader reports this key as unexpected. Verify that the
        # separate Stanford projection really loaded the exact saved matrix.
        with safe_open(CACHE / "colbert/model.safetensors", framework="pt") as f:
            projection = f.get_tensor("linear.weight")
            assert projection.shape == (96, 384)
            assert any(
                v.shape == projection.shape and torch.equal(v, projection)
                for v in self.multi.parameters()
            )

    def project(self, q):
        return self.dense.embed([PREFIX + q, q], 256, 2)[0]

    def encode(self, q):
        return array(self.multi.encode_query([q], batch_size=1, show_progress_bar=False)[0])

    def build(self, docs):
        for i in range(0, len(docs), 768):
            b = self.multi.encode_document(
                docs[i : i + 768], batch_size=16, show_progress_bar=False
            )
            yield [array(v) for v in b]

    def prepare(self, name, docs, offsets):
        if name == "text":
            return Text(docs, offsets)
        if name == "sparse":
            return Lexicon(docs)
        if name == "dense":
            return self.dense.embed(docs, 512, 16)[0]
        if name == "late":
            return Store.from_rows(self.build(docs))
        raise KeyError(name)

    def runtime(self, parts):
        return Reader(parts, self.models, self.project, self.encode, self.cap)


def write_book(system, j, docs, offsets):
    parts = {}
    writing = []
    for name in PARTS["all"]:
        t = clock()
        item = system.prepare(name, docs, offsets)
        s = clock()
        # Round trip of this process's own object only. No external pickle input.
        with tempfile.TemporaryFile(dir=CACHE) as f:
            pickle.dump(item, f, protocol=5)
            f.flush()
            length = f.tell()
            del item
            f.seek(0)
            r = clock()
            parts[name] = pickle.load(f)
            end = clock()
        writing.append(
            dict(
                book=j,
                part=name,
                prepare=s - t,
                save=r - s,
                load=end - r,
                seconds=end - t,
                bytes=length,
            )
        )
        print("write", j, name, length, round(end - t, 2), flush=True)
    return parts, writing


def summarize_output(reader, question, mode):
    start = clock()
    result = reader.request(question, mode)
    end = clock()
    ids = result.plan.open()[0]
    restart = clock()
    total = sum(len(reader.text.format(result.plan.open(price)[0])) for price in ALTER)
    stop = clock()
    assert len(result.direct) == len(reader.text.format(ids))
    return result, dict(
        latency=end - start,
        sweep=stop - restart,
        bytes=len(result.direct),
        across=total,
        paid=result.paid,
        rounds=result.rounds,
        tokens=result.tokens,
        lines=len(result.plan.ids),
    )


def language(j, outputs, x, system):
    # First use of labels and the original full-precision scores. None participate in timing.
    y = gold(j)
    d = panel(j)
    _, _, truth, _ = conditional(d, system.learner, system.cap)
    cost = quantize(np.log([len(p.split()) for p in x["docs"]]))
    for i, block in enumerate(outputs):
        probes = [set(y["aligned"][k]) for k in y["target"][i]]
        eligible = int(j != 37 and all(probes))
        reference = precise(truth[i], cost, 8)
        prior = reference.open()[0]
        expected = block["all"][0]
        for mode, (result, stats) in block.items():
            a = result.plan.open()[0]
            b = result.plan.open(1)[0]

            def hit(addr, probes=probes):
                return sum(bool(p.intersection(addr)) for p in probes)

            if mode in POLICIES:
                assert np.array_equal(expected.plan.ids, result.plan.ids)
                assert np.array_equal(expected.plan.scores, result.plan.scores)
                assert np.array_equal(expected.plan.costs, result.plan.costs)
                assert expected.direct == result.direct
            assert np.array_equal(a, [r[0] for r in orjson.loads(result.direct)])
            yield dict(
                book=j,
                row=i,
                method=mode,
                **stats,
                eligible=eligible,
                match_full=int(np.array_equal(a, expected.plan.open()[0])),
                match_original=int(np.array_equal(a, prior)),
                shared=len(set(a).intersection(prior)) / len(a),
                original_hit=int(hit(prior) == len(probes)),
                original_fraction=hit(prior) / len(probes),
                complete=int(hit(a) == len(probes)),
                fraction=hit(a) / len(probes),
                breve=int(hit(b) == len(probes)),
                error=0,
            )


@torch.inference_mode()
def run(system, j, n=None):
    x = full(j)
    questions = x["questions"][:n]
    assert len(questions) == len(set(questions))
    parts, build = write_book(system, j, x["docs"], x["offsets"])
    reader = system.runtime(parts)
    outputs = []
    rng = np.random.default_rng(41309 + j)
    t = clock()
    for i, q in enumerate(questions):
        order = rng.permutation(METHODS).tolist()
        block = {h: summarize_output(reader, q, h) for h in order}
        outputs.append(block)
        if (i + 1) % 32 == 0:
            print("asked", j, i + 1, round(clock() - t, 2), flush=True)
    d = list(language(j, outputs, x, system))
    print("verified", j, len(d), round(clock() - t, 2), flush=True)
    return build, d


def aggregate(name, construction, rows):
    data = pd.DataFrame(rows)
    fees = pd.DataFrame(construction)
    full_cost = fees.groupby("book").seconds.sum()
    records = []
    for (j, mode), a in data.groupby(["book", "method"]):
        cost = fees[(fees.book == j) & fees.part.isin(PARTS[mode])]
        val = a[a.eligible == 1]
        records.append(
            dict(
                book=j,
                method=mode,
                n=len(a),
                usable=len(val),
                write=cost.seconds.sum(),
                all_cost=full_cost[j],
                ask=a.latency.sum(),
                sweep=a.sweep.sum(),
                total=cost.seconds.sum() + a.latency.sum(),
                bytes=cost.bytes.sum(),
                p50=np.median(a.latency),
                p95=np.quantile(a.latency, 0.95),
                hit=val.complete.mean(),
                fraction=val.fraction.mean(),
                original=val.original_hit.mean(),
                breve=val.breve.mean(),
                match_full=a.match_full.mean(),
                match_original=a.match_original.mean(),
                shared=a.shared.mean(),
                tokens=a.tokens.mean(),
                rounds=a["rounds"].mean(),
                paid=a.paid.mean(),
                lines=a.lines.mean(),
            )
        )
    write(name + "_books", records)
    out = []
    ref = sum(a["total"] for a in records if a["method"] == "all")
    for mode, a in pd.DataFrame(records).groupby("method"):
        y = data[data.method == mode]
        out.append(
            dict(
                method=mode,
                n=len(y),
                books=len(a),
                usable=a.usable.sum(),
                write=a.write.sum(),
                ask=a.ask.sum(),
                total=a.total.sum(),
                full_time=ref,
                bytes=a.bytes.sum(),
                cold_speed=ref / a.total.sum(),
                p50=np.median(y.latency),
                p95=np.quantile(y.latency, 0.95),
                sweep=y.sweep.sum(),
                move_us=1e6 * y.sweep.mean() / len(ALTER),
                hit=a.hit.mean(),
                fraction=a.fraction.mean(),
                original=a.original.mean(),
                breve=a.breve.mean(),
                match_full=y.match_full.mean(),
                match_original=y.match_original.mean(),
                shared=y.shared.mean(),
                tokens=y.tokens.mean(),
                rounds=y["rounds"].mean(),
                paid=y.paid.mean(),
                lines=y.lines.mean(),
                error=y.error.sum(),
            )
        )
    write(name, out)


def main(args):
    torch.set_num_threads(args.threads)
    name = "price_live_" + args.part
    queue = titles(args.part) if args.part != "pilot" else [16]
    extension("demand")
    extension("price_path")
    system = System()
    write(name + "_startup", system.times)
    rows, fees = [], []
    for j in queue:
        gc.collect()
        a, b = run(system, j, 9 if args.part == "pilot" else None)
        fees.extend(a)
        rows.extend(b)
        write(name + "_write", fees)
        write(name + "_queries", rows)
        aggregate(name, fees, rows)
    print(pd.read_csv(RESULTS / (name + ".csv"))[["method", "total", "ask", "hit", "match_full"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["pilot", "val", "test"])
    p.add_argument("--threads", type=int, default=2)
    main(p.parse_args())
