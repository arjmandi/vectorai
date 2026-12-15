"""Independent one-workload service invocations and the finite-audit contract."""

import hashlib
import sys
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import pandas as pd

from src.aperture import Head
from src.audit_order import overlaps, pack
from src.audit_policy import strength, threshold
from src.audit_run import Reader, sample
from src.data import CACHE, RESULTS, squad
from src.finite_audit import plan
from src.lens import Reader as Library
from src.lens import write as encode
from src.net import Net
from src.rank_forecast import law, opening
from src.survey_read import Verifier, prepare

from .common import score, write
from .contest_fit import read as load_law
from .continue_causal import execute
from .continue_select import chosen
from .live import population, sync
from .queue_live import prepare as setup
from .witness_data import keys
from .witness_run import run as survey
from .witness_select import chosen as old

SEED = 8175203
ORDER = 41139


@dataclass(frozen=True)
class Arm:
    name: str
    rule: str
    goal: str = "point"
    head: bool = True
    protection: bool = True


def arms():
    a = old()["point"]
    c = chosen()
    service = [
        Arm("full", "all", head=False, protection=False),
        Arm("reverse", "reverse", head=False, protection=False),
        Arm("flex", "flex", head=False, protection=False),
        Arm("flat3", "three", protection=False),
        Arm("audit", a["main"]),
        Arm("equal", a["matched"]),
        Arm("cheap_equal", "equal_cheap"),
        Arm("gate", a["simple"]),
        Arm("once", a["single"]),
        Arm("price", c["point"]["all"]["winner"]),
        Arm("field", c["point"]["all"]["field"]),
        Arm("network", c["point"]["all"]["network"]),
        Arm("cheap_gate", c["point"]["cheap"]["simple"]),
        Arm("full_arc", "all", goal="arc", protection=False),
        Arm("price_arc", c["arc"]["all"]["winner"], goal="arc"),
        Arm("field_arc", c["arc"]["all"]["field"], goal="arc"),
    ]
    return {s.name: s for s in service}


def standard(a, first_response, key):
    order = opening(a)
    if key == "law_winner":
        return law(a, order, first_response, load_law(), False)[0][:, :, 0, 0]
    if key == "cheap":
        return a["prior"] + 2 * a["head"][:, :, 2]
    if key.startswith("simple_"):
        best = strength(a["prior"][np.arange(len(order)), order[:, 0]], first_response)
        return threshold(a, best, float(key[7:]))
    raise ValueError(key)


def process(a, buy, arm):
    n, m = a["ids"].shape
    if not arm.protection:
        reader = Reader(a, buy)
        if arm.rule == "three":
            r = opening(a)[:, :3]
            reader.request(np.repeat(np.arange(n), 3), r.ravel())
        else:
            assert arm.rule in ("all", "reverse", "flex")
            k = np.arange(n * m)
            if arm.rule == "reverse":
                k = k[::-1]
            reader.request(k // m, k % m)
        return reader.report(-1)
    rule = plan(n, n // 100)
    if "__" in arm.rule:
        return execute(a, buy, arm.goal, arm.rule, rule, SEED)
    return survey("live", a, buy, arm.rule, arm.goal, rule, SEED, fast=standard)


def view(a, reply, arc):
    active = reply.mask
    y = strength(a["prior"], reply.paid)
    if not arc:
        return np.arange(y.shape[1]) == reply.choice[:, None], y, None
    v = 2 * a["head"][:, :, 2]
    path = overlaps(y, v)
    count = np.bitwise_count(path & pack(active)[:, None, None]).min(2)
    return active & (count == 0), y, v


def offer(net, a, reply, arc):
    valid, y, v = view(a, reply, arc)
    # Return exact source spans and, for a path, the coefficients and stable tie rank.
    texts = []
    curves = []
    for i, j in zip(*np.nonzero(valid), strict=True):
        doc = int(a["ids"][i, j])
        left, right = map(int, reply.paid[i, j, :2])
        s = net.pages[doc][left:right]
        if not s:
            raise ValueError("Empty reading")
        if reply.choice[i] == j:
            texts.append(s)
        if arc:
            curves.append((int(i), int(j), doc, left, right, s, float(y[i, j]), float(v[i, j])))
    assert len(texts) == len(valid)
    return valid, texts, curves


def arrival(net, questions, arm, batch=32):
    start = sync()
    a, qids, pre = prepare(net, questions, arm.head)
    reader = Verifier(net, qids, a["ids"], flex=arm.rule == "flex", batch=batch)
    ready = sync()
    result = process(a, reader, arm)
    end = sync()
    visible, texts, curves = offer(net, a, result, arm.goal == "arc")
    finish = sync()
    t = reader.meter
    if (
        t["visits"] != result.mask.sum()
        or t["tokens"] != reader.pair_cost.sum()
        or t["padded"] < t["tokens"]
    ):
        raise ArithmeticError("Inconsistent bill")
    np.testing.assert_array_equal(result.mask, reader.pair_cost > 0)
    n = len(questions)
    log = dict(
        method=arm.name,
        goal=arm.goal,
        policy=arm.rule,
        protection=arm.protection,
        n=n,
        kind="single" if arm.head else "direct",
        warm=finish - start,
        rounds=len(result.waves),
        waves="|".join(map(str, result.waves)),
        returned=int(visible.sum()),
        path_rows=len(curves),
        **pre,
        **t,
        format=finish - end,
        decision=end - ready - t["packing"] - t["reader"] - t["decode"],
    )
    data = dict(
        ids=a["ids"],
        prior=a["prior"],
        mask=result.mask,
        pay=result.paid,
        selected=result.choice,
        visible=visible,
        fee=reader.pair_cost,
        observed=a.get("head"),
    )
    return data, texts, log


def score_arrival(source, rows, data, texts):
    i = np.arange(len(rows))
    j = data["selected"]
    doc = data["ids"][i, j]
    edges = data["pay"][i, j, :2].astype(int)
    metrics = np.zeros((len(i), 4))
    for k, item in enumerate(texts):
        left, right = edges[k]
        assert item == source.docs[doc[k]][left:right]
        hit = float(doc[k] == source.labels[rows[k]])
        em, f1 = score(item, source.refs[rows[k]])
        metrics[k] = [em, f1, hit, hit * f1]
    return np.column_stack([rows, doc, edges, metrics, data["mask"].sum(1), data["fee"].sum(1), j])


def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()


def compare(arm, x, full, base):
    n = len(x["ids"])
    h = x["mask"]
    delta = np.abs(x["pay"][h] - full["pay"][h])
    p = plan(n, n // 100)
    hits = sample(p, np.random.default_rng(SEED))
    omitted = (~h & base["visible"]).any(1)
    miss = (base["visible"] != x["visible"]).any(1)
    change = x["selected"] != full["selected"]
    if arm.protection:
        assert np.all(h[hits])
    h0 = x.get("observed")
    h1 = base.get("observed")
    return dict(
        changed=int(change.sum()),
        miss=int(miss.sum()),
        omitted=int(omitted.sum()),
        limit=p.misses,
        failed=int(miss.sum() > p.misses),
        sample=p.audit if arm.protection else 0,
        max_error=float(delta.max()),
        different_calls=int((delta != 0).any(1).sum()),
        different_inputs=int((x["ids"] != base["ids"]).sum()),
        prior_change=int((x["prior"] != base["prior"]).sum()),
        head_change=int((h0 != h1).sum()) if h0 is not None and h1 is not None else -1,
        extra_unexpected=int((miss != omitted).sum()),
        raw_hash=digest(x["pay"][h]),
        input_hash=digest(x["ids"]),
        head_hash=digest(h0) if h0 is not None else "none",
    )


def validation(job, methods, rows, log, data, quality):
    table = []
    valid = True
    ix = {}
    common = data["full_arc"]["observed"]
    for row in log:
        key = row["method"]
        arm = methods[key]
        x = data[key]
        base = data["full_arc" if arm.goal == "arc" else "full"]
        info = compare(arm, x, data["full"], base)
        if key != "flex":
            valid &= all(
                info[f] == 0
                for f in (
                    "max_error",
                    "different_calls",
                    "different_inputs",
                    "prior_change",
                    "extra_unexpected",
                )
            )
            if arm.head:
                valid &= np.array_equal(common, x["observed"])
        ix[key + "_score"] = quality[key]
        ix[key + "_mask"] = x["mask"]
        ix[key + "_offer"] = x["visible"]
        metrics = quality[key][:, 4:8].mean(0)
        table.append(
            dict(
                **row,
                **info,
                reads=row["visits"] / len(rows),
                f1=metrics[1],
                em=metrics[0],
                source=metrics[2],
                supported=metrics[3],
            )
        )
    for rec in table:
        rec["numerical_pass"] = bool(valid)
        rec["conditional_contract"] = bool(rec["protection"] and valid)
    write(job, table)
    np.savez_compressed(RESULTS / (job + ".npz"), **ix)
    print("numerical", valid, flush=True)
    return valid


def smoke():
    mx.set_default_device(mx.cpu)
    source = squad("check")
    rows = population(source)[:13]
    q = [source.queries[i] for i in rows]
    docids = list(dict.fromkeys(source.labels[rows].tolist() + list(range(13))))
    docs = [source.docs[i] for i in docids]
    encoder, network = Net("bge", mx.float32), Net("reader", mx.float32)
    head = Head("main", mx.float32)
    where = CACHE / "survey_smoke"
    encode(where, encoder, head, docs, 8)
    net = Library(where, encoder, network, head)
    a, qs, _ = prepare(net, q)

    def once(r):
        r = np.asarray(r)
        verify = Verifier(net, qs, a["ids"], batch=6)
        answer = verify(r // 8, r % 8)
        return answer[np.argsort(r)], verify.meter

    y, m = once(np.arange(104))
    z, d = once(np.arange(104)[::-1])
    np.testing.assert_array_equal(y, z)
    print("cpu", m["tokens"], d["padded"], flush=True)
    # Use a larger number of distinct positions for a disjoint simulation of every rule.
    g = np.arange(128) % len(q)
    b = {k: v[g] for k, v in a.items()}
    y = y.reshape(len(q), 8, 5)[g]
    records = []
    for key, arm in arms().items():
        r = process(b, lambda i, j: y[i, j], arm)
        wanted, strings, _ = offer(net, b, r, arm.goal == "arc")
        assert len(strings) == len(g)
        records.append(dict(name=key, calls=int(r.mask.sum()), returned=int(wanted.sum())))
        print(key, records[-1]["calls"], flush=True)
    write("survey_smoke", records)


def run(phase):
    assert phase in ("pilot", "test")
    amount, split = (256, "check") if phase == "pilot" else (10000, "test")
    job = "survey_live_" + phase
    alpha = arms()
    sources = squad(split)
    population_ = population(sources)
    rows = population_[:amount]
    rows = rows[keys([sources.queries[i] for i in rows])]
    q = [sources.queries[i] for i in rows]
    warm = [sources.queries[i] for i in population_[-16:]]
    assert len(set(q + warm)) == len(q) + len(warm)
    net = setup(
        job,
        sources.docs,
        {k: dict(kind="single" if arm.head else "direct") for k, arm in alpha.items()},
    )
    for key in ("full", "audit"):
        t = alpha[key]
        arrival(net["single" if t.head else "direct"][0], warm, t)
    initial = pd.read_csv(RESULTS / (job + "_setup.csv")).set_index("kind")
    ledger = []
    data = {}
    quality = {}
    for h, key in enumerate(np.random.default_rng(ORDER).permutation(list(alpha)).tolist()):
        arm = alpha[key]
        mode = "single" if arm.head else "direct"
        v, texts, rec = arrival(net[mode][0], q, arm)
        data[key] = v
        quality[key] = score_arrival(sources, rows, v, texts)
        rec.update(
            stage=h,
            write=initial.loc[mode, "write"],
            reload=initial.loc[mode, "reload"],
            storage=initial.loc[mode, "bytes"],
        )
        rec["total"] = rec["write"] + rec["reload"] + rec["warm"]
        ledger.append(rec)
        print(job, h, key, rec["visits"], round(rec["total"], 3), flush=True)
    ok = validation(job, alpha, rows, ledger, data, quality)
    if not ok:
        raise ArithmeticError("Live read contract needs re-examination")


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "smoke":
            smoke()
        else:
            run(job)
