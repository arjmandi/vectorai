"""Commit every service result, including order and terminal choice, without loading grades."""

import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from src.beacon import full_fees, require
from src.beacon_field import POWERS, SIZE
from src.beacon_record import digest
from src.chime_fit import positions
from src.data import CACHE
from src.fusion import Decision
from src.overtake_trial import changes
from src.rescue_fixed import EXTRA, make, validate
from src.rescue_policy import MATCH, ORDER, Search, added, plan
from src.velocity_store import check_seals
from src.verdict_policy import PANELS, Answer

from .common import write
from .nearby_stream import questions, streams
from .overtake_select import info, law
from .reader_replay import records
from .rescue_estimate import initial, prepare
from .rescue_select import PATH
from .scout_select import features
from .verdict_service import capture

HOME = CACHE / "rescue"


def serve(panel, readers, rules, raw):
    output = {}
    logs = []
    cache = {}
    details = {}
    for key, (rule, count) in rules.items():
        reader = readers[rule.before, rule.after_time]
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
        self.pair = initial(y, words, matches)
        self.values = distribution
        self.last = None

    def __getitem__(self, key):
        if self.last != key:
            self.reader = Search(prepare(self.pair, *key), self.values)
            self.last = key
        return self.reader


def store(panel, items, orders, codes, update):
    HOME.mkdir(exist_ok=True, parents=True)
    file = HOME / (panel + "-actions.npz")
    np.savez_compressed(
        file,
        orders=orders,
        update=update,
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
        require(
            set(t) == {"mask", "trace", "code", "orders", "codes", "update"}, "Unexpected fields"
        )
        orders, codes = t["orders"], t["codes"]
        validate(y, raw, orders, codes, t["update"])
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
    for a, b in zip(MATCH[::2], MATCH[1::2], strict=True):
        require(
            np.array_equal(items[a].act.trace, items[b].act.trace)
            and np.array_equal(items[a].act.mask, items[b].act.mask),
            "Vote changed purchases",
        )
    return items, codes


def main():
    check_seals(
        "RESCUE-PLAN",
        "RESCUE-FIT",
        "RESCUE-FIT-CODE",
        "RESCUE-SELECT",
        "RESCUE-SELECT-CODE",
        "RESCUE-SERVICE-CODE",
        "SCOUT-SERVICE",
        "SCOUT-INPUTS",
        "GATHER-MODELS",
        "OVERTAKE-SELECT",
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
        orders, codes = make(y, *bank.pair, raw)
        # Reconstruct the voting score after all orders are complete for independent checks.
        correction = added(bank.pair[1].after(*positions(y), raw.reshape(-1, 7))).reshape(-1, 8)
        stamp = store(panel, items, orders, codes, correction)
        row = dict(
            panel=panel,
            n=n,
            policies=len(items),
            fixed=len(EXTRA),
            **ids,
            stream_sha=h.hexdigest(),
            action_sha=stamp,
            data_seconds=service - begin,
            service_seconds=end - service,
            runs=sum(r["obtained"] == "run" for r in logs),
        )
        restore(row, logs, y, ids, raw)
        actions.extend(logs)
        metadata.append(row)
        print(panel, len(logs), row["runs"], round(perf_counter() - begin, 3), flush=True)
        del items, bank, y, raw, words, orders, codes
    write("rescue_service", metadata)
    write("rescue_actions", actions)
    print("verified", len(actions), "answer and acquisition records", flush=True)


if __name__ == "__main__":
    main()
