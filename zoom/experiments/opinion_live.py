"""Component and direct end-to-end timings for the locked one-eighth inspection.

For first and both partial paths, start with plain documents and execute fresh.
For public and full review, share exactly the public subtotal on identical inputs.
"""

import json
import sys
import time

import numpy as np

from experiments.clause_calibrate import DEST, inputs
from experiments.clause_inference import restore, write
from experiments.clause_lex import combine, vectorizers
from experiments.clause_service import calibrate
from experiments.opinion_select import READERS, check
from src.clause_bert import Public, prepare
from src.clause_data import raw, read
from src.clause_serve import LexicalReader, SharedReader, extract, respond
from src.obligation import Inputs
from src.opinion_buy import PRIMARY, order, price
from src.opinion_law import KEYS, PER_DOCUMENT, blend, show
from src.opinion_scores import columns, pairs, point
from src.opinion_serving import check_observations, reviewed, select, specialize


def setup(name):
    t = time.perf_counter()
    if name == "shared":
        net = SharedReader(restore("mean"), "full")
    elif name == "lexical":
        net = LexicalReader(vectorizers, combine)
    elif name == "external":
        net = Public()
    else:
        raise ValueError(name)
    spec = json.loads((DEST / (name + ".json")).read_bytes())
    return net, spec, time.perf_counter() - t


def first_read(book, docs, units, choices):
    t = time.perf_counter()
    items = []
    times = {}
    for name in READERS[:2]:
        reader, spec, _ = units[name]
        reader.prepare(book, docs)
        x = reader.buy(0, 17)
        u = calibrate(book, x, spec)
        items.append(u)
        times[name] = time.perf_counter() - t
        t = time.perf_counter()
    first = blend(book, *items, **choices["first"])
    z = show(book, first)
    times["merge"] = time.perf_counter() - t
    return first, z, items, times


def check_hidden(book, x, active, spec, score):
    # Replacing every unrequested report must leave every requested result unchanged.
    visible = np.repeat(active, np.diff(book.ptr), axis=0)
    fields = {}
    for name, value in vars(x).items():
        mask = active if name in ("mention", "sign", "guess") else visible
        fields[name] = np.where(mask, value, 1 if name == "guess" else 8.0)
    changed = Inputs(**fields)
    again = calibrate(book, changed, spec)
    count, error = check_observations(book, active, score, again)
    if count or error > 1.0e-11:
        raise ArithmeticError("Unpurchased topic affected output")
    return error


def ref(book, full, ids, units, choices, costs, keys):
    at = np.concatenate([np.arange(full.ptr[i], full.ptr[i + 1]) for i in ids])
    values = []
    for name in READERS:
        x = calibrate(full, inputs(full, name), units[name][1])
        values.append({k: x[k][ids if k in PER_DOCUMENT else at] for k in KEYS})
    left, right, public = values
    law = blend(book, left, right, **choices["first"])
    z = show(book, law)
    act = np.ones_like(costs, bool)
    result = {"first": (law, z, ~act), "external": (public, show(book, public), act)}
    for name in ["paid", *keys]:
        use = act if name == "paid" else select(book, law, z, left, right, costs, name)
        y, views = reviewed(book, law, z, public, use, choices["paid"])
        result[name] = (y, views, use)
    return result


def compare(book, x, z, observed, expected):
    y, w, ref = expected
    return dict(
        purchases=np.count_nonzero(ref != observed),
        decisions=np.count_nonzero(y["guess"] != x["guess"]),
        cards=np.count_nonzero((z != w).any(1)),
        spans=np.count_nonzero(z != w),
        raw_error=abs(y["raw"] - x["raw"]).max(),
        prob_error=abs(y["prob"] - x["prob"]).max(),
        mention_error=abs(y["mentioned"] - x["mentioned"]).max(),
        positive_error=abs(y["positive"] - x["positive"]).max(),
    )


def run(phase):
    import torch

    if phase not in ("pilot", "test"):
        raise ValueError(phase)
    torch.set_num_threads(2)
    stage = "dev" if phase == "pilot" else "test"
    choices = check()
    full = read(stage)
    raw_docs = raw(stage)["documents"]
    ids = order(full.text)[0][:1] if phase == "pilot" else np.arange(len(full))
    book = extract(full, ids)
    docs = [{k: raw_docs[i][k] for k in ("text", "spans")} for i in ids]
    keys = [PRIMARY, choices["direct"]]
    if keys != ["attainable", "class_change"]:
        raise ValueError("Check locked policies")
    units = {k: setup(k) for k in READERS}
    print("ready", phase, len(book), [round(units[k][2], 3) for k in units], flush=True)
    records = []
    stored = {}
    audits = []
    totals = None
    for name in ("first", *keys, "paid"):
        t0 = time.perf_counter()
        first, z, (a, b), cost = first_read(book, docs, units, choices)
        t1 = time.perf_counter()
        common = units["shared"][0].work
        active = np.zeros_like(first["guess"], bool)
        x, w = first, z
        price_s = allocate_s = public_s = scale_s = second_s = 0.0
        windows = tokens = 0
        setup_first = units["shared"][2] + units["lexical"][2]
        setup_public = 0.0
        if name != "first":
            net, spec, setup_public = units["external"]
            data = prepare(docs, book.keys, book.claims)
            costs = price(book, data)
            if totals is None:
                totals = costs.copy()
            elif not np.array_equal(totals, costs):
                raise ValueError("Unstable invoice")
            t2 = time.perf_counter()
            price_s = t2 - t1
            active = (
                np.ones_like(costs, bool)
                if name == "paid"
                else select(book, first, z, a, b, costs, name)
            )
            t3 = time.perf_counter()
            allocate_s = t3 - t2

            def report(k, n, name=name, t3=t3):
                print("specialist", name, k, n, round(time.perf_counter() - t3, 2), flush=True)

            out, windows, tokens = specialize(book, data, active, net, report=report)
            t4 = time.perf_counter()
            public_s = t4 - t3
            if windows != costs[active].sum():
                raise ValueError("Incomplete appointment")
            pub = calibrate(book, out, spec)
            t5 = time.perf_counter()
            scale_s = t5 - t4
            x, w = reviewed(book, first, z, pub, active, choices["paid"])
            second_s = time.perf_counter() - t5
        t6 = time.perf_counter()
        payload = respond(book, x, w, 0)
        t7 = time.perf_counter()
        stored[name] = x, w, active
        fields = dict(
            phase=phase,
            documents=len(book),
            method=name,
            setup_s=setup_first + setup_public,
            shared_s=cost["shared"],
            lexical_s=cost["lexical"],
            merge_s=cost["merge"],
            price_s=price_s,
            allocate_s=allocate_s,
            public_s=public_s,
            scale_s=scale_s,
            second_s=second_s,
            show_s=0.0,
            emit_s=t7 - t6,
            elapsed=t7 - t0,
            bytes=len(payload),
            shared_windows=common.windows,
            shared_tokens=common.tokens,
            shared_padded=common.padded,
            topics=int(active.sum()),
            windows=windows,
            tokens=tokens,
            padded=512 * windows,
            all_padded=512 * windows + common.padded,
            shared_public=0,
        )
        records.append(fields)
        if name != "first":
            hidden = check_hidden(book, out, active, spec, pub)
            audits.append(
                dict(method=name, topics=active.sum(), windows=windows, unpaid_max=hidden)
            )
        if name == "paid":
            # Public inference has identical inputs for both baselines. Only the
            # second postprocessing path (no first read) is performed separately.
            t8 = time.perf_counter()
            mask = show(book, pub)
            t9 = time.perf_counter()
            public_payload = respond(book, pub, mask, 0)
            t10 = time.perf_counter()
            stored["external"] = pub, mask, active
            records.append(
                {
                    **fields,
                    "method": "external",
                    "setup_s": setup_public,
                    "shared_s": 0.0,
                    "lexical_s": 0.0,
                    "merge_s": 0.0,
                    "allocate_s": 0.0,
                    "second_s": 0.0,
                    "show_s": t9 - t8,
                    "emit_s": t10 - t9,
                    "elapsed": price_s + public_s + scale_s + (t10 - t8),
                    "bytes": len(public_payload),
                    "shared_windows": 0,
                    "shared_tokens": 0,
                    "shared_padded": 0,
                    "all_padded": 512 * windows,
                    "shared_public": 1,
                }
            )
        print("ready", name, windows, round(t7 - t0, 3), flush=True)
    reference = ref(book, full, ids, units, choices, totals, keys)
    checks = []
    if stage == "test":
        answers = book.marks(release=True)
    for name, (x, w, bought) in stored.items():
        parity = compare(book, x, w, bought, reference[name])
        if stage == "test":
            y, use = pairs(answers.tag, x["guess"], columns(book, answers, w))
            parity.update(point(y, use))
        print("parity", name, parity["purchases"], parity["decisions"], parity["cards"], flush=True)
        checks.append(dict(method=name, **parity))
    for label, rows in [("live", records), ("parity", checks), ("mask", audits)]:
        write("opinion_" + label + "_" + phase, rows)


if __name__ == "__main__":
    run(sys.argv[1])
