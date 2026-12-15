"""Time one reader at a time on never-answered requests. No answer key enters a service."""

import gc
import hashlib
import sys
from collections import Counter
from time import perf_counter

import orjson
import torch
import zstandard as zstd

from src.absence import HOME
from src.absence_basis import BGE
from src.absence_broadcast import Broadcast
from src.absence_live import Plan, Reader
from src.absence_memory import Bank, Original, Single, Templates
from src.absence_work import distinct, fingerprint
from src.native import extension

from .absence_basis import restore as basis
from .absence_data import entries
from .absence_depth import restore as depth
from .absence_fit import restore as fixed
from .absence_gate import fees, loader
from .absence_grade import decisions
from .absence_roberta import Reference
from .common import write
from .fact_encode import trained

OPEN = (
    "early_linear",
    "early_flow",
    "mid_linear",
    "mid_flow",
    "ends",
    "many",
    "frozen",
    "roberta",
    "basis_flow",
    "basis_local",
    "basis_joint",
    "store_flow",
    "store_local",
    "flow_option_500",
    "flow_direct_500",
    "flow_risk_500",
    "flow_confidence_500",
    "linear_option_500",
    "flow_option_625",
    "flow_option_750",
    "flow_option_875",
    "cap_flow_reserve_500",
    "cap_flow_share_500",
    "cap_flow_direct_500",
    "cap_flow_confidence_500",
    "cap_flow_risk_500",
    "cap_linear_reserve_500",
    "cap_flow_reserve_625",
    "cap_flow_reserve_750",
    "cap_flow_reserve_875",
)
CLOSED = (
    "flow_many",
    "local_many",
    "flow_one",
    "flow_ends",
    "local_ends",
    "local_one",
    "previous",
    "roberta",
    "index_flow",
    "table_flow",
    "index_local",
    "table_local",
)
COUNTS = (
    "batches",
    "visits",
    "tokens",
    "padded",
    "available",
    "readouts",
    "templates",
    "template_bytes",
    "sources",
    "source_tokens",
    "bank_bytes",
    "coordinate_bytes",
    "read_tokens",
    "capped",
)


def config(job):
    if job == "open":
        return 0, OPEN
    if job == "closed":
        return "closed", CLOSED
    raise KeyError(job)


def family(arm):
    if arm.startswith("store_"):
        return "basis_" + arm.split("_")[1]
    if arm.startswith(("index_", "table_")):
        return arm.split("_")[1] + "_many"
    return arm


def init(job, method, threads):
    mode, names = config(job)
    if method not in names:
        raise KeyError(method)
    c = decisions(mode)
    tag = family(method)
    if tag == "roberta":
        return Original(Reference(threads), c[tag])
    if job == "closed":
        writer = trained("flow64-4", threads, True) if tag == "previous" else fixed(*tag.split("_"))
        if method.startswith(("index_", "table_")):
            return Broadcast(writer, c[tag], method.startswith("table_"))
        return Single(writer, c[tag])
    if tag.startswith("basis_"):
        model = basis(mode, tag.split("_")[1], threads)
        return Bank(model, c[tag], Templates(BGE().initial()), method.startswith("store_"))
    net = depth(None if tag == "frozen" else mode, threads)
    if tag in c:
        return Reader(net, c, Plan(tag))
    if tag.startswith("cap_"):
        from src.absence_batch import Capped

        from .absence_cap import load

        _, head, rule, budget = tag.split("_")
        allocation = load(mode, head)[rule, int(budget)]
        g = None if rule == "confidence" else loader(mode, head)
        return Capped(net, c, g, head, allocation)
    head, rule, budget = tag.split("_")
    price = fees(mode, head)[rule, int(budget)]
    g = None if rule == "confidence" else loader(mode, head)
    return Reader(net, c, Plan(rule, head, price), g)


def path(job, test, run, arm):
    return HOME / f"timed-{job}-{test}-{run}-{arm}.zst"


def workload(job, phase):
    mode, _ = config(job)
    pilot = phase == "pilot"
    if not pilot and phase != "test":
        raise KeyError(phase)
    dataset = list(entries(mode, "check" if pilot else "test"))
    ids, queries = distinct(dataset, count=256 if pilot else 10000, known=job == "closed")
    as_questions = [dataset[i].request() for i in ids]
    return ids, queries, as_questions


def parts(n):
    if n <= 0:
        raise ValueError("Empty service")
    last = 0
    for end in (1, 10, 100, *range(512, n, 512), n):
        if last < end <= n:
            yield last, end
            last = end


def bench(job, phase, run, arm, queries, rendered, threads):
    gc.collect()
    n = len(queries)
    requests = rendered if arm == "roberta" else queries
    begin = perf_counter()
    serve = init(job, arm, threads)
    start = perf_counter()
    load = start - begin
    history = []
    encoded = []
    cumulative = 0.0
    for i, (lo, hi) in enumerate(parts(n)):
        before = perf_counter()
        answers, depths, bill = serve(requests[lo:hi])
        response = orjson.dumps(answers)
        elapsed = perf_counter() - before
        if len(answers) != hi - lo or len(depths) != len(answers):
            raise ArithmeticError("Missing answer")
        encoded.append(orjson.dumps((lo, hi, answers, [int(v) for v in depths])))
        cumulative += elapsed
        costs = Counter(map(int, depths))
        history.append(
            dict(
                job=job,
                phase=phase,
                run=run,
                arm=arm,
                threads=threads,
                part=i,
                lo=lo,
                hi=hi,
                n=hi - lo,
                load_s=load,
                serve_s=elapsed,
                cumulative_s=cumulative,
                total_s=load + cumulative,
                early=costs[1],
                mid=costs[2],
                full=costs[3],
                **{name: bill[name] for name in COUNTS},
                returned=sum(bool(r[1]) for r in answers),
                response_bytes=len(response),
                sha256=hashlib.sha256(response).hexdigest(),
            )
        )
    path(job, phase, run, arm).write_bytes(zstd.ZstdCompressor().compress(b"\n".join(encoded)))
    print(job, run, arm, n, round(load, 4), round(cumulative, 4), flush=True)
    return history


def main(job, phase, threads=2):
    torch.set_num_threads(threads)
    for ext in ("absence_scan", "absence_queries", "flow_scan"):
        extension(ext)
    mode, models = config(job)
    _, queries, rendered = workload(job, phase)
    print(job, phase, len(queries), fingerprint(queries), flush=True)
    all_rows = []
    prefix = f"absence_{job}_{phase}_service"
    for run in range(1 if phase == "pilot" else 2):
        for arm in models if run == 0 else models[::-1]:
            all_rows.extend(bench(job, phase, run, arm, queries, rendered, threads))
            write(prefix, all_rows)


if __name__ == "__main__":
    main(*sys.argv[1:3])
