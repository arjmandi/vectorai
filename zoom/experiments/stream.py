"""Choose kernels on the four shortest titles. Ranking correctness is checked after timing."""

import time

import numpy as np

from src.rays_data import VOLUMES
from src.stream import RULES, Service, identical, select, summarize

from .common import write
from .water_live import prepared


def trial(service, q, static, order, methods, rng):
    n = len(service.p.lam)
    inputs = {"context": q["v"], "static": static}
    rows = []
    for i in order:
        a, c = q["ptr"][i : i + 2]
        for mode in rng.permutation(list(inputs)):
            u = inputs[mode][a:c]
            ids = q["ids"][a:c]
            start = time.perf_counter_ns()
            request = service.form(u, ids)
            params = request.arrays()
            setup = (time.perf_counter_ns() - start) * 1e-9
            reply = {}
            for j, name in enumerate(rng.permutation(methods).tolist()):
                start = time.perf_counter_ns()
                x = service.get(params, name)
                seconds = (time.perf_counter_ns() - start) * 1e-9
                rows.append(
                    dict(
                        input=mode,
                        index=i,
                        terms=c - a,
                        method=name,
                        position=j,
                        seconds=seconds,
                        setup=setup,
                        opened=x["opened"],
                        groups=n,
                        pairs=x["pairs"],
                        set_cert=int(x["set"]),
                        order_cert=int(x["order"]),
                    )
                )
                reply[name] = x
            ref = reply["paragraph"]
            for x in reply.values():
                identical(ref, x)
    return rows


def main():
    rows = []
    methods = sorted(RULES)
    for book in VOLUMES:
        shared, p, q = prepared(book)
        service = Service(shared, p)
        static = shared.table[q["ids"]]
        rng = np.random.default_rng(128701 + book)
        trial(service, q, static, [0, 1], methods, rng)
        for t in (0, 1):
            order = rng.permutation(len(q["ptr"]) - 1)
            part = trial(service, q, static, order, methods, rng)
            rows.extend(dict(book=book, trial=t, **r) for r in part)
            print(book, t, len(rows), flush=True)
    if len(rows) != 406 * 2 * 2 * len(methods):
        raise ValueError("Missing pilot timings")
    results = summarize(rows, methods)
    winners = select(results)
    for row in results:
        if row["input"] == "both":
            print(row["method"], round(row["seconds"], 4), round(row["median"] * 1000, 4))
    write("stream_pilot", rows)
    write("stream_times", results)
    write("stream_pick", winners)


if __name__ == "__main__":
    main()
