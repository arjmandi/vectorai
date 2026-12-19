"""Measure whether a property table can replace the writer within its fixed contract."""

import gc
import hashlib
import sys
from collections import Counter
from time import perf_counter

import orjson
import torch

from src.absence_archive import ROLES, Index, pack, record, unpack
from src.absence_broadcast import Broadcast
from src.absence_live import Batch, batches, reply
from src.absence_memory import codes, source
from src.fact_codec import RELATIONS

from .absence_fit import restore
from .absence_grade import decisions
from .absence_service import workload
from .common import write


def addresses(queries):
    keys = list(dict.fromkeys(source(x) for x in queries))
    new = Counter(source(x) for x in queries)
    return keys, max(new.values())


def inspection(rows, keys):
    totals = Counter(
        sentences=len(keys),
        possible=len(keys) * len(ROLES),
        given=0,
        multiple=0,
        positions=0,
        longest=0,
        blank=0,
        chars=0,
        raw_records=0,
        most=0,
    )
    for s, b in zip(keys, rows, strict=True):
        v = unpack(b, len(s[1]))
        if record(v) != b:
            raise ArithmeticError("Noncanonical record")
        counts = [len(z) for z in v]
        found = sum(c > 0 for c in counts)
        totals.update(
            given=found,
            multiple=sum(c > 1 for c in counts),
            blank=int(not found),
            positions=sum(counts),
            chars=sum(y - x for z in v for x, y in z),
            raw_records=len(b),
        )
        totals["longest"] = max(totals["longest"], max(counts))
        totals["most"] = max(totals["most"], found)
    return dict(totals)


def query(archive, direct, questions):
    t0 = perf_counter()
    store = Index.load(archive, expand=direct)
    t1 = perf_counter()
    outputs = [store.answer(q.title, q.sentence, q.property) for q in questions]
    data = orjson.dumps(outputs)
    t2 = perf_counter()
    return dict(
        expand=int(direct),
        load_s=t1 - t0,
        read_s=t2 - t1,
        served=len(questions),
        bytes_requested=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    ), store


@torch.inference_mode()
def verify(model, keys, choice, indexes):
    start = perf_counter()
    inputs = codes(keys)
    checked = 0
    for ids in batches(inputs, 4096):
        batch = Batch.from_rows([inputs[i] for i in ids])
        raw = model(batch.ids, batch.shape).numpy()
        for role in ROLES:
            sub = raw[:, :, RELATIONS.index(role), :]
            from src.absence_decision import propose

            offers = propose(sub, batch.shape.numpy() >= 3, batch.left, batch.right)
            for i, v in zip(ids, offers, strict=True):
                key = keys[i]
                actual = reply(v, key[1], choice)
                if any(j.answer(*key, role) != actual for j in indexes):
                    raise ArithmeticError((i, role, "Record mismatch"))
                checked += 1
    return dict(checked=checked, checked_s=perf_counter() - start)


def compile_one(rule, passage, run, threads):
    gc.collect()
    keys, most = addresses(passage)
    t0 = perf_counter()
    choice = decisions("closed")[rule + "_many"]
    model = restore(rule, "many")
    plan = Broadcast(model, choice)
    t1 = perf_counter()
    bill = plan.prepare(keys)
    t2 = perf_counter()
    rows = [plan.index.rows[k] for k in keys]
    packed = pack(keys, rows)
    t3 = perf_counter()
    size = len(pack(keys))
    counts = inspection(rows, keys)
    probes = []
    stores = []
    for expand in (False, True) if run == 0 else (True, False):
        stats, s = query(packed, expand, passage)
        probes.append(
            dict(
                rule=rule,
                run=run,
                threads=threads,
                **stats,
                write_s=t2 - t1,
                init_s=t1 - t0,
                archive_s=t3 - t2,
                bytes=len(packed),
                text_bytes=size,
                more=len(packed) - size,
            )
        )
        stores.append(s)
    if probes[0]["sha256"] != probes[1]["sha256"]:
        raise ArithmeticError("Index disagreement")
    extra = verify(model, keys, choice, stores)
    summary = dict(
        rule=rule,
        run=run,
        threads=threads,
        source_tokens=bill["source_tokens"],
        queries=len(passage),
        most_queries=most,
        **counts,
        **extra,
    )
    print(summary, flush=True)
    return probes, summary


def main(phase, threads=2):
    torch.set_num_threads(threads)
    _, items, _ = workload("closed", phase)
    all_rows = []
    totals = []
    for run, names in enumerate((("flow", "local"), ("local", "flow"))):
        for name in names:
            records, detail = compile_one(name, items, run, threads)
            all_rows.extend(records)
            totals.append(detail)
        if phase == "pilot":
            break
    write(f"absence_{phase}_books", all_rows)
    write(f"absence_{phase}_positions", totals)


if __name__ == "__main__":
    main(sys.argv[1])
