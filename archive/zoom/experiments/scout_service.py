"""Commit every service result, including order and terminal choice, without loading grades."""

import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from src.beacon import full_fees, require
from src.beacon_field import POWERS, SIZE
from src.beacon_record import digest
from src.data import CACHE
from src.fusion import Decision
from src.gather import lexical
from src.overtake import Reader
from src.overtake_trial import changes
from src.scout import EXTRA, ORDER, ORDERED, PROFILES, plan, raw_rank
from src.velocity_store import check_seals
from src.verdict_policy import PANELS, Answer
from src.yardstick import replay, validate

from .common import write
from .gather_grade import access
from .nearby_compare import get
from .nearby_stream import questions, streams
from .overtake_select import info, law
from .reader_replay import records
from .scout_select import PATH, features
from .verdict_service import capture

HOME = CACHE / "scout"


def serve(panel, readers, rules, raw):
    output = {}
    logs = []
    cache = {}
    details = {}
    for key, (rule, count) in rules.items():
        reader = readers[rule.view]
        if (rule, count) in cache:
            source = cache[rule, count]
            answer = output[source]
            seconds = 0.0
            diff = details[source]
        else:
            start = perf_counter()
            answer = reader.replay(raw, rule, count)
            seconds = perf_counter() - start
            source = "run"
            cache[rule, count] = key
            diff = changes(reader, rule, answer)
        if count is not None:
            require(
                (SIZE[answer.act.mask] == count).all() and not diff["reordered"],
                "Changed fixed control",
            )
        output[key] = answer
        details[key] = diff
        logs.append(dict(**answer.summary(panel, key, seconds), obtained=source, **diff))
    require(tuple(output) == ORDER, "Missing policies")
    return output, logs


class Bank:
    def __init__(self, y, words, distribution, matches):
        self.matches = matches
        self.lex = lexical(y, words)
        self.source = {"raw": raw_rank(matches)}
        self.y = y
        self.words = words
        self.distribution = distribution
        self.last = None
        self.seconds = 0.0

    def __getitem__(self, key):
        if self.last != key:
            t = perf_counter()
            if key in ORDERED:
                x = access(key).observe(self.y, self.words, self.matches, self.lex)
                self.source[key] = x.values["source"]
            else:
                x = get(key.removeprefix("legacy_")).observe(self.y, self.words)
            self.current = Reader(x, self.distribution)
            self.last = key
            self.seconds += perf_counter() - t
        return self.current


def store(panel, items, orders, codes):
    HOME.mkdir(exist_ok=True, parents=True)
    file = HOME / (panel + "-actions.npz")
    np.savez_compressed(
        file,
        orders=orders,
        codes=codes,
        mask=np.stack([a.act.mask for a in items.values()]),
        trace=np.stack([a.act.trace for a in items.values()]),
        code=np.stack([a.code for a in items.values()]),
    )
    return digest(file)


def restore(data, logs, y, ids, raw):
    panel = data["panel"]
    file = HOME / (panel + "-actions.npz")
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
        require(set(t) == {"mask", "trace", "code", "orders", "codes"}, "Unexpected fields")
        orders, codes = t["orders"], t["codes"]
        validate(y, raw, orders, codes, profiles=PROFILES)
        require(int(data["fixed"]) == len(EXTRA), "Missing fixed policies")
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
    return items, codes


def main():
    check_seals(
        "SCOUT-PLAN",
        "SCOUT-INPUTS",
        "SCOUT-SELECT-CODE",
        "SCOUT-SELECT",
        "SCOUT-SERVICE-CODE",
        "GATHER-GRADE",
        "GATHER-MODELS",
        "OVERTAKE-SELECT",
        "NEARBY-FIT",
        "YARDSTICK-SERVICE-CODE",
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
        bank = Bank(y, words, distribution, features(panel, y))
        service = perf_counter()
        items, logs = serve(panel, bank, rules, raw)
        end = perf_counter()
        orders, codes = map(
            np.stack,
            zip(*(replay(y, bank.source[k], u, v, raw) for k, u, v in PROFILES), strict=True),
        )
        stamp = store(panel, items, orders, codes)
        row = dict(
            panel=panel,
            n=n,
            policies=len(items),
            fixed=len(EXTRA),
            **ids,
            stream_sha=h.hexdigest(),
            action_sha=stamp,
            data_seconds=service - begin,
            forecast_seconds=bank.seconds,
            service_seconds=end - service - bank.seconds,
            runs=sum(r["obtained"] == "run" for r in logs),
        )
        restore(row, logs, y, ids, raw)
        actions.extend(logs)
        metadata.append(row)
        print(panel, len(logs), row["runs"], round(perf_counter() - begin, 3), flush=True)
        del items, bank, y, raw, words, orders, codes
    write("scout_service", metadata)
    write("scout_actions", actions)
    print("verified", len(actions), "answer and acquisition records", flush=True)


if __name__ == "__main__":
    main()
