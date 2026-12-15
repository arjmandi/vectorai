"""Time the fresh MLX component after a separately measured CPU service.

An arm receives a question, source addresses, corresponding text and 161
first-stage features. No cached expensive outputs are accepted.
"""

import json
import sys
import time

import mlx.core as mx
import numpy as np
import orjson
import pandas as pd
from catboost import CatBoostClassifier

from src.data import RESULTS
from src.native import extension
from src.net import Net

from .bridge_topics import root
from .common import write
from .hop_combined import block, path, predict
from .hop_data import titles
from .hop_eval import records
from .hop_policy import marked, sort, take
from .reread_eval import label, outcomes
from .reread_fit import NET, Prior, forecast
from .reread_plan import BLOCK, CONFIGS, allocate, increments, purchase, simple, strategy


def stamp():
    mx.synchronize()
    return time.perf_counter()


def agents(task):
    candidates = pd.read_csv(RESULTS / (task + "_reread_val.csv"))
    fixed = candidates[(candidates.kind == "fixed") & (candidates.share <= 0.25)]
    chosen = (
        fixed.sort_values(["objective", "share", "method"], ascending=[False, True, True])
        .iloc[0]
        .method
    )
    spec = json.loads(label(task).read_text())
    plans = {
        "base": "prior_none_0_base",
        "direct": "rank_fixed_8_local",
        "fixed": chosen,
        "simple": spec["2"]["simple"],
        "selected": spec["2"]["best"],
        "proposed": spec["2"]["proposed"],
        "half": spec["4"]["best"],
        "large": "review_full_32_local",
        "unrestricted": "review_full_32_all",
    }
    return plans


def prepare(net, docs, prompts, ids, selected):
    a, b = np.nonzero(selected)
    pairs = [(prompts[i], docs[ids[i, j]]) for i, j in zip(a, b, strict=True)]
    net.t.enable_truncation(max_length=384)
    tokens = net.t.encode_batch(pairs)
    size = np.zeros(selected.shape, int)
    size[a, b] = [len(v.ids) for v in tokens]
    return size, dict(zip(zip(a, b, strict=True), tokens, strict=True))


def physical(net, seq, size, selected, batch=12):
    a, b = np.nonzero(selected)
    paid = size[a, b]
    if paid.size and not (paid > 0).all():
        raise ValueError("Missing tokens")
    order = np.argsort(paid, kind="stable")
    values = np.full(size.shape, np.nan, "f")
    work = 0
    for start in range(0, len(order), batch):
        chunk = order[start : start + batch]
        width = int((paid[chunk].max() + 7) // 8 * 8)
        inputs = np.full((len(chunk), width), net.pad, np.int32)
        for i, k in enumerate(chunk):
            inputs[i, : paid[k]] = seq[a[k], b[k]].ids
        values[a[chunk], b[chunk]] = net.predict(inputs)
        work += inputs.size
    return values, work


class Server:
    def __init__(self, task):
        self.task = task
        self.setup = []
        for name, loader in [
            ("prior", lambda: Prior(task)),
            ("unrestricted", lambda: CatBoostClassifier().load_model(path(task, "large_all"))),
            ("reviewer", lambda: Net(NET)),
        ]:
            start = stamp()
            setattr(self, name, loader())
            self.setup.append(dict(part=name, seconds=stamp() - start))
        extension("reread")
        extension("allowance")

    def serve(self, request, corpus, method):
        start = stamp()
        docs = corpus["docs"]
        offsets = corpus["offsets"]
        prompts, ids, x = request
        rule, mode, width, readout = method.split("_")
        width = int(width)
        all_pairs = np.ones(ids.shape, bool)
        simple_fixed = mode == "fixed" and rule == "rank" and readout == "local"
        full = mode == "full"
        predicted = None
        quota = -1
        if full:
            use = all_pairs
            base = np.zeros(ids.shape)
        else:
            if readout == "model" or mode == "batch" or rule in CONFIGS:
                predicted = self.prior.encode(x)
                w = predicted["odds"]
            else:
                w = np.exp(np.clip(predict(self.prior.base, x), -15.0, 15.0))
            base = np.log(w)
            use = np.zeros_like(all_pairs)
        if mode == "none":
            price = np.zeros(ids.shape, int)
            seq = {}
        elif full or simple_fixed:
            if simple_fixed:
                use = np.argsort(sort(w), axis=1) < width
            price, seq = prepare(self.reviewer, docs, prompts, ids, use)
        else:
            price, seq = prepare(self.reviewer, docs, prompts, ids, all_pairs)
            if mode == "batch" or mode == "sum":
                _, order, benefit = strategy(predicted, price, rule, mode)
                use, quota = allocate(order, price, benefit, width)
            elif mode == "simple":
                order, signal = simple(w, price)[rule]
                use, quota = allocate(order, price, increments(order, signal), width)
            elif mode == "fixed":
                if rule in CONFIGS:
                    channel, profile, goal = CONFIGS[rule]
                    order, _ = purchase(forecast(predicted, channel, profile), goal, price)
                else:
                    order = simple(w, price)[rule][0]
                use = np.argsort(order, axis=1) < width
            else:
                raise ValueError(mode)
        planned = stamp()
        values, padded = physical(self.reviewer, seq, price, use)
        read = stamp()
        if readout == "all":
            assert use.all()
            design = block({"x": x, NET: values, "ids": ids}, "large_all")
            scores = predict(self.unrestricted, design)
        elif readout == "local":
            scores = self.prior.revise(x, values, base, use)
        elif readout == "model":
            s = np.full(ids.shape, -1, int)
            s[use] = self.prior.observed(values[use])
            channel, profile, _ = CONFIGS.get(rule, CONFIGS["joint"])
            scores = np.log(forecast(predicted, channel, profile).posterior(s))
        elif readout == "base":
            scores = base
        else:
            raise ValueError(readout)
        ranked = sort(scores)
        answer = take(ids, ranked[:, :8])
        payloads = [orjson.dumps([(int(k), offsets[k], docs[k]) for k in row]) for row in answer]
        end = stamp()
        if not (np.isfinite(values) == use).all() or not np.isfinite(scores).all():
            raise ValueError("Incorrect paid response table")
        if quota >= 0 and price[use].sum() > quota:
            raise ArithmeticError("Overrun")
        for raw, row in zip(payloads, answer, strict=True):
            assert [v[0] for v in orjson.loads(raw)] == list(row)
        costs = dict(
            n=len(ids),
            plan=planned - start,
            verify=read - planned,
            finish=end - read,
            seconds=end - start,
            reads=use.sum(),
            skips=(~use.any(1)).sum(),
            tokens=price[use].sum(),
            padded=padded,
            prepared=price.sum(),
            quota=quota,
            response=sum(map(len, payloads)),
        )
        return ranked, costs

    def warm(self):
        sentences = ["Some clouds appeared.", "Rosa crossed the bridge."]
        queries = ["What happened after the rain?"]
        ids = np.arange(2)[None, :]
        paid = np.ones_like(ids, bool)
        lengths, tokens = prepare(self.reviewer, sentences, queries, ids, paid)
        new, _ = physical(self.reviewer, tokens, lengths, paid)
        old = self.reviewer.batch([(queries[0], x) for x in sentences], n=12, limit=384)
        np.testing.assert_array_equal(new[0], old)


def load(folder, j, start):
    with np.load(folder / f"ask-{j}-{start}.npz", allow_pickle=False) as f:
        return f["questions"].tolist(), f["ids"], f["x"]


def timed(server, j, methods, smoke=False):
    folder = root(server.task) / "service"
    t = stamp()
    corpus = orjson.loads((folder / f"passages-{j}.json").read_bytes())
    text = stamp() - t
    rng = np.random.default_rng(952982 + j)
    calls, orders, ids, questions = [], {k: [] for k in methods}, [], []
    front = pd.read_csv(
        RESULTS / (server.task + "_reread_front_" + ("pilot" if j == 16 else "test") + ".csv")
    )
    n = int(front.loc[front.book == j, "n"].iloc[0])
    for start in range(0, n, BLOCK):
        at = stamp()
        q, ix, x = load(folder, j, start)
        loading = stamp() - at
        if smoke:
            q, ix, x = q[:1], ix[:1], x[:1]
        ids.append(ix)
        questions += q
        for slot, key in enumerate(rng.permutation(methods).tolist()):
            order, costs = server.serve((q, ix, x), corpus, key)
            calls.append(dict(book=j, start=start, slot=slot, method=key, loading=loading, **costs))
            orders[key].append(order)
            print(j, start, key, round(costs["seconds"], 3), int(costs["reads"]), flush=True)
        if smoke:
            break
    assert len(questions) == (1 if smoke else n)
    # First access to labels or archived inputs for evaluation.
    book, y = records(j, server.task)
    assert book["docs"] == corpus["docs"] and book["questions"][: len(questions)] == questions
    table = pd.DataFrame(calls)
    if smoke:
        return [], calls
    truth = marked(book, y, np.vstack(ids), j)
    keep = truth["aligned"].copy()
    if server.task == "volume" and j == 37:
        keep[:] = False
    four = keep & (truth["hops"] == 4)
    logs = []
    for key in methods:
        answer = np.vstack(orders[key])
        complete, coverage, hit = outcomes(answer, truth)
        spent = table[table.method == key]
        values = spent[
            [
                "plan",
                "verify",
                "finish",
                "seconds",
                "reads",
                "skips",
                "tokens",
                "padded",
                "prepared",
                "response",
            ]
        ].sum()
        read = text + spent.loading.sum()
        init = float(front.loc[front.book == j, "total"].iloc[0])

        def avg(value, mask):
            return value[mask].mean() if mask.any() else np.nan

        logs.append(
            dict(
                book=j,
                method=key,
                n=n,
                eligible=keep.sum(),
                four_n=four.sum(),
                complete=avg(complete, keep),
                coverage=avg(coverage, keep),
                hit1=avg(hit, keep),
                four=avg(complete, four),
                front=init,
                load=read,
                review=read + values.seconds,
                total=init + read + values.seconds,
                **values.to_dict(),
            )
        )
    return logs, calls


def main(task, part):
    assert task in ("hop", "volume") and part in ("test", "pilot", "smoke")
    if part == "smoke":
        mx.set_default_device(mx.cpu)
    plans = agents(task)
    unique = list(dict.fromkeys(plans.values()))
    tag = f"{task}_reread_live_{part}"
    machine = Server(task)
    machine.warm()
    if part != "smoke":
        write(tag + "_setup", machine.setup)
        write(tag + "_plan", [dict(role=name, method=p) for name, p in plans.items()])
    stats, rows = [], []
    for j in [16] if part in ("pilot", "smoke") else titles(part):
        b, a = timed(machine, j, unique, part == "smoke")
        rows += a
        stats += b
        if part != "smoke":
            write(tag + "_books", stats)
            write(tag + "_blocks", rows)
    if part != "smoke":
        from .reread_times import analyse

        analyse(task, part)


if __name__ == "__main__":
    main(*sys.argv[1:])
