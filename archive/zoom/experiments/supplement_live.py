"""Fresh retrieval, exact first span and full text for a series of nested evidence views."""

import argparse
import json
import time

import mlx.core as mx
import numpy as np

from src.aperture import predict
from src.data import CACHE, OUT, squad
from src.fast_field import FastField
from src.lens import Reader, answer, complete
from src.lens import write as encode
from src.net import Net
from src.suggestions import score as corrections
from src.supplement import continue_reading, practical

from .common import bootstrap, score, write
from .live import population
from .secondary import FILE as SECONDARY
from .secondary import priority
from .suggestions import BASE
from .supplement import CONFIG

DEPTHS = (1, 3, 5, 8)


def sync():
    mx.synchronize()
    return time.perf_counter()


def methods():
    rules = json.loads(CONFIG.read_bytes())
    policy = {f"direct{k}": dict(fixed=k) for k in (1, 2, 3, 4, 8)}
    policy["full"] = dict(fixed=8, bounded=True)
    policy["answer"] = dict(signal="extra", threshold=0, ordering="direct")
    for tag in (
        "spill_direct_primary",
        "gap_direct_primary",
        "risk_robust_primary",
        "risk_direct_primary",
        "extra_direct_primary",
    ):
        policy[tag] = rules[tag]
    configs = json.loads(SECONDARY.read_bytes())
    for label in (
        "first_dflow_late",
        "spill_dflow_late",
        "spill_dflow_plain",
        "spill_donce_late",
        "spill_dlocal_late",
    ):
        settings = configs[label]
        base = policy["answer" if settings["mode"] == "first" else "spill_direct_primary"]
        policy[label] = dict(**base, head=settings["tag"], refine=settings)
    for k in (1, 2, 4, 8):
        policy[f"field{k}"] = dict(fixed=k, head="dflow", gain=2.0)
    for k in ("answer", "spill_direct_primary"):
        policy["field_" + k] = dict(**policy[k], head="dflow", gain=2.0)
    return policy


def service(reader, requests, settings, batch):
    q, ids, b = reader.retrieve(requests, "head" in settings)
    n, m = ids.shape
    charges = np.zeros(n, int)
    observed = np.zeros((n, m, 8), "f")
    if "head" in settings:
        raw, _ = predict(reader.head, q, reader.docs, ids)
        feature = raw[:, :, 2]
        if settings.get("gain"):
            b = b + settings["gain"] * feature
            sorted_ids = np.argsort(-b, axis=1, kind="stable")
            b = np.take_along_axis(b, sorted_ids, 1)
            ids = np.take_along_axis(ids, sorted_ids, 1)

    def evaluate(rows, cols):
        work = []
        for i, j in zip(rows, cols, strict=True):
            doc = ids[i, j]
            v = complete(q.ids(i), reader.docs.ids(doc), doc, j)
            charges[i] += len(v[0])
            work.append(v)
        raw = answer(reader.model, work, batch)
        assert np.array_equal(raw[:, 0], cols)
        z = np.zeros((len(raw), 8), "f")
        z[:, :5] = raw[:, 1:]
        observed[rows, cols] = z
        return z

    def verify(rows, k):
        return evaluate(rows, np.full(len(rows), k))

    row = np.arange(n)
    if "fixed" in settings:
        k = settings["fixed"]
        obs = evaluate(np.repeat(row, k), np.tile(np.arange(k), n)).reshape(n, k, 8)
        y = (
            corrections(obs, BASE)
            if settings.get("bounded")
            else 1.5 * (obs[:, :, 2] - 0.5 * obs[:, :, 3])
        )
        order = np.argsort(-(b[:, :k] + y), axis=1, kind="stable")
        order = np.column_stack([order, np.tile(np.arange(k, m), (n, 1))])
        selected = obs[row, order[:, 0]]
        counts = np.full(n, k)
    elif settings["ordering"] == "direct" and settings["signal"] != "risk":
        order, counts, selected = practical(b, verify, BASE, settings)
    else:
        order, counts, selected, _ = continue_reading(b, verify, BASE, settings)
    if "refine" in settings:
        cfg = settings["refine"]
        order = priority(
            b,
            corrections(observed, BASE),
            feature,
            counts,
            order[:, 0],
            **{k: cfg[k] for k in ("gain", "strength", "fallback", "bonus")},
        )
    addresses = np.take_along_axis(ids, order, axis=1)
    reply = []
    for i, ranking in enumerate(addresses):
        primary = int(ranking[0])
        lo, hi = reader.docs.coordinates(primary, *map(int, selected[i, :2]))
        originals = tuple(reader.pages[int(index)] for index in ranking)
        while lo < hi and originals[0][lo].isspace():
            lo += 1
        while hi > lo and originals[0][hi - 1].isspace():
            hi -= 1
        evidence = tuple(originals[:k] for k in DEPTHS)
        reply.append(
            (
                originals[0][lo:hi],
                primary,
                lo,
                hi,
                evidence,
                ranking,
                int(counts[i]),
                int(charges[i]),
            )
        )
    return reply


def run(n, block, batch, name):
    policies = methods()
    data = squad("test")
    selected = population(data)
    if n + 16 > len(selected):
        raise ValueError("Insufficient independent warmup")
    rows = selected[:n]
    warm = [data.queries[i] for i in selected[-16:]]
    t = sync()
    encoder = Net("bge")
    network = Net("reader")
    encoder.embed(["warm encoder"])
    network.batch([("Which word?", "Just one word.")])
    load = sync() - t
    types = {k: v.get("head", "plain") for k, v in policies.items()}
    readers, overhead, metadata = {}, {}, []
    for head in sorted(set(types.values())):
        where = CACHE / f"{name}_index_{head}"
        origin = sync()
        module = FastField(head) if head != "plain" else None
        layers = sync() - origin
        before = sync()
        size = encode(where, encoder, module, data.docs)
        mid = sync()
        readers[head] = Reader(where, encoder, network, module)
        ready = sync()
        overhead[head] = ready - before
        metadata.append(
            dict(
                head=head,
                n=n,
                block=block,
                batch=batch,
                bytes=size,
                load_models=load + layers,
                params=0
                if module is None
                else (OUT / f"aperture-{head}.safetensors").stat().st_size,
                write=mid - before,
                load=ready - mid,
            )
        )
    setup = {k: overhead[h] for k, h in types.items()}
    write(name + "_setup", metadata)
    for tag, cfg in policies.items():
        service(readers[types[tag]], warm, cfg, batch)
    rng = np.random.default_rng(815)
    decisions = {k: [] for k in policies}
    times = {k: [] for k in policies}
    blocks = []
    started = sync()
    for lo in range(0, n, block):
        part = rows[lo : lo + block]
        requests = [data.queries[i] for i in part]
        for pos, tag in enumerate(rng.permutation(list(policies)).tolist()):
            start = sync()
            out = service(readers[types[tag]], requests, policies[tag], batch)
            elapsed = sync() - start
            times[tag].append(elapsed)
            blocks.append(dict(policy=tag, start=lo, n=len(part), position=pos, seconds=elapsed))
            for i, (text, doc, a, b, extracts, addresses, reads, tokens) in zip(
                part, out, strict=True
            ):
                assert data.docs[doc][a:b] == text
                assert len(set(addresses)) == 8
                assert all(x == extracts[-1][:k] for x, k in zip(extracts, DEPTHS, strict=True))
                em, f1 = score(text, data.refs[i])
                hit = [int(data.labels[i] in addresses[:k]) for k in DEPTHS]
                decisions[tag].append(
                    [i, doc, a, b, reads, tokens, em, f1, f1 * hit[0], *hit, *addresses]
                )
        if lo % (4 * block) == 0:
            print(name, lo + len(part), n, round(sync() - started, 1), flush=True)
            write(name + "_blocks", blocks)
    write(name + "_blocks", blocks)
    values = {k: np.array(v) for k, v in decisions.items()}
    cost = {k: np.array(v) for k, v in times.items()}
    ref = values["full"]
    summary = []
    diffs = []
    group = data.cluster[rows]
    rng = np.random.default_rng(327)
    draws = rng.integers(len(cost["full"]), size=(4000, len(cost["full"])))
    for k, a in values.items():
        t = cost[k].sum()
        assert np.array_equal(a[:, 0], rows)
        stats = dict(
            policy=k,
            n=n,
            head=types[k],
            setup=setup[k],
            service=t,
            seconds=setup[k] + t,
            ms=1000 * t / n,
            reads=a[:, 4].mean(),
            tokens=a[:, 5].mean(),
            em=a[:, 6].mean(),
            f1=a[:, 7].mean(),
            grounded=a[:, 8].mean(),
            hit1=a[:, 9].mean(),
            hit3=a[:, 10].mean(),
            hit5=a[:, 11].mean(),
            hit8=a[:, 12].mean(),
            changed_answer=int((a[:, 1:4] != ref[:, 1:4]).any(1).sum()),
        )
        summary.append(stats)
        print(
            k,
            round(t + setup[k], 3),
            round(stats["f1"], 5),
            round(stats["hit3"], 5),
            stats["changed_answer"],
            flush=True,
        )
        for tag, h in values.items():
            if k == tag:
                continue
            ratio = (setup[tag] + cost[tag][draws].sum(1)) / (setup[k] + cost[k][draws].sum(1))
            lo, hi = np.quantile(ratio, [0.025, 0.975])
            z = dict(
                policy=k,
                baseline=tag,
                ratio=(setup[tag] + cost[tag].sum()) / (setup[k] + t),
                lo=lo,
                hi=hi,
            )
            for field, j in (("f1", 7), ("hit1", 9), ("hit3", 10), ("hit5", 11)):
                delta, left, right = bootstrap(a[:, j] - h[:, j], group, n=3000)
                z.update({field: delta, field + "_lo": left, field + "_hi": right})
            diffs.append(z)
    write(name, summary)
    write(name + "_diff", diffs)
    np.savez_compressed(CACHE / (name + "_decisions.npz"), **values)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--name", default="supplement_live")
    run(**vars(p.parse_args()))
