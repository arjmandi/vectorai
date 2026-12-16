"""Commit every service result, including order and terminal choice, without loading grades."""

import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from src.beacon import full_fees, require
from src.beacon_field import POWERS
from src.beacon_record import digest
from src.data import CACHE
from src.fusion import Decision
from src.overtake import Reader
from src.overtake_trial import ORDER, plan, serve
from src.velocity_store import check_seals
from src.verdict_policy import PANELS, Answer

from .common import write
from .nearby_compare import get
from .nearby_stream import questions, streams
from .overtake_select import PATH, info, law
from .reader_replay import records
from .verdict_service import capture

HOME = CACHE / "overtake"


class Bank:
    def __init__(self, y, words, distribution):
        self.y = y
        self.words = words
        self.distribution = distribution
        self.last = None
        self.seconds = 0.0

    def __getitem__(self, key):
        if self.last != key:
            t = perf_counter()
            self.current = Reader(get(key).observe(self.y, self.words), self.distribution)
            self.last = key
            self.seconds += perf_counter() - t
        return self.current


def store(panel, items):
    HOME.mkdir(exist_ok=True, parents=True)
    file = HOME / (panel + ".npz")
    np.savez_compressed(
        file,
        mask=np.stack([a.act.mask for a in items.values()]),
        trace=np.stack([a.act.trace for a in items.values()]),
        code=np.stack([a.code for a in items.values()]),
    )
    return digest(file)


def restore(data, logs, y, ids):
    panel = data["panel"]
    file = HOME / (panel + ".npz")
    require(
        int(data["n"]) == PANELS[panel]
        and int(data["policies"]) == len(ORDER)
        and digest(file) == data["action_sha"]
        and all(data[k] == v for k, v in ids.items()),
        "Changed acquisitions",
    )
    logs = [r for r in logs if r["panel"] == panel]
    require(tuple(r["method"] for r in logs) == ORDER, "Wrong log order")
    with np.load(file, allow_pickle=False) as t:
        require(set(t) == {"mask", "trace", "code"}, "Unexpected fields")
        mask, trace, code = (t[k] for k in ("mask", "trace", "code"))
    require(mask.shape == trace.shape == code.shape == (len(ORDER), PANELS[panel]), "Bad receipts")
    fees = full_fees(y)
    items = {}
    for i, name in enumerate(ORDER):
        bill = (fees * ((mask[i, :, None] & POWERS) > 0)).sum(1)
        a = Answer(Decision(mask[i], trace[i], bill), code[i]).checked(y)
        require(
            all(
                str(logs[i][k]) == str(v)
                for k, v in a.summary(panel, name, 0.0).items()
                if k != "seconds"
            ),
            "Charge or answer changed",
        )
        ref = logs[i]["obtained"]
        if ref != "run":
            require(
                ref in items
                and np.array_equal(a.act.trace, items[ref].act.trace)
                and np.array_equal(a.code, items[ref].code),
                "Different repeated plan",
            )
        items[name] = a
    return items


def main():
    check_seals(
        "OVERTAKE-PLAN",
        "OVERTAKE-SELECT-CODE",
        "OVERTAKE-SELECT",
        "OVERTAKE-SERVICE-CODE",
        "NEARBY-FIT",
        "NEARBY-FIT-CODE",
        "NEARBY-CHECK-CODE",
        "TILT-SERVICE",
        "TILT-SERVICE-CODE",
    )
    distribution = law()
    require(
        records("overtake_scores")
        == [{k: str(v) for k, v in r.items()} for r in info(distribution)],
        "Changed reply distribution",
    )
    rules = plan(json.loads(PATH.read_text()))
    metadata = []
    actions = []
    queries = questions()
    for panel, n in PANELS.items():
        begin = perf_counter()
        y, raw, ids = capture(panel)
        words = streams(panel, y, queries)
        h = sha256()
        for v in (words.question, words.qp, words.document, words.dp, words.addresses):
            h.update(np.ascontiguousarray(v))
        bank = Bank(y, words, distribution)
        service = perf_counter()
        items, logs = serve(panel, bank, rules, raw)
        end = perf_counter()
        stamp = store(panel, items)
        row = dict(
            panel=panel,
            n=n,
            policies=len(items),
            **ids,
            stream_sha=h.hexdigest(),
            action_sha=stamp,
            data_seconds=service - begin,
            forecast_seconds=bank.seconds,
            service_seconds=end - service - bank.seconds,
            runs=sum(r["obtained"] == "run" for r in logs),
        )
        restore(row, logs, y, ids)
        actions.extend(logs)
        metadata.append(row)
        print(panel, len(logs), row["runs"], round(perf_counter() - begin, 3), flush=True)
        del items, bank, y, raw, words
    write("overtake_service", metadata)
    write("overtake_actions", actions)
    print("verified", len(actions), "answer and acquisition records", flush=True)


if __name__ == "__main__":
    main()
