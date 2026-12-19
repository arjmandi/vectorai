"""Short-sentence transfer on the intersection of 21 supported properties."""

import json
import sys
from time import perf_counter

import numpy as np
import torch

from src.absence import clean
from src.absence_field import solve
from src.data import RESULTS
from src.edge_data import DIR, VERSIONS, gold, inputs, items
from src.edge_decide import choose, matches
from src.edge_measure import Inventory
from src.edge_sentence import aligned, ordered, readout, sentences, supported
from src.fact_codec import encode

from .absence_data import entries
from .absence_fit import restore
from .absence_grade import decisions
from .common import write
from .edge_fit import addresses, margins

WRITERS = ("flow", "local")
PLAN = RESULTS / "edge_sentence_prices.json"


def arrange(packed, cap=4096):
    order = np.argsort([len(p.ids) for p in packed], kind="stable")
    for start in range(0, len(order), 64):
        block = order[start : start + 64]
        n = len(packed[block[-1]].ids)
        for offset in range(0, len(block), cap // n):
            idx = block[offset : offset + cap // n]
            m = max(len(packed[j].ids) for j in idx)
            x, c = np.zeros((2, len(idx), m), "l")
            for i, j in enumerate(idx):
                p = packed[j]
                x[i, : len(p.ids)] = p.ids
                c[i, : len(p.ids)] = p.shape
            yield idx, torch.from_numpy(x), torch.from_numpy(c)


@torch.inference_mode()
def emit(model, lines, packed, channels):
    mentions = {}
    free = {}
    fragments = []
    volume = 0
    elapsed = 0.0
    k = len(channels)
    selected = list(channels.values())
    start = perf_counter()
    for rows, ids, shape in arrange(packed):
        volume += ids.numel()
        a = perf_counter()
        out = model(ids, shape).permute(0, 2, 1, 3)[:, selected]
        fields = (out - out[:, :, :1]).contiguous().numpy()
        elapsed += perf_counter() - a
        valid = np.repeat((shape.numpy() >= 3), k, axis=0)
        width = fields.shape[2]
        best, links = solve(fields.reshape(-1, width, 2), valid)
        for r, idx in enumerate(rows):
            select = slice(r * k, (r + 1) * k)
            readout(
                lines[idx],
                packed[idx],
                fields[r],
                links[select],
                best[select],
                channels,
                free,
                mentions,
                fragments,
            )
    summary = dict(padded=volume, forward=elapsed, seconds=perf_counter() - start)
    return dict(free=ordered(free), mentions=ordered(mentions)), np.asarray(fragments), summary


def path(split):
    return DIR / f"sentence_{split}.npz"


def prepare(split):
    if split == "test" and not PLAN.exists():
        raise FileNotFoundError("Set all prices on development first")
    torch.set_num_threads(1)
    shared = supported()
    docs = inputs(split)
    led = {clean(x.text) for x in entries("closed", "fit")}
    rows = []
    pairs = 0
    for i, doc in enumerate(docs):
        rows.extend(sentences(doc, i, pairs))
        n = len(doc.entities)
        pairs += n * (n - 1)
    start = perf_counter()
    packed = [encode(q.subject, (q.sentence,)) for q in rows]
    encoding = perf_counter() - start
    available = {j for q in rows for j, _, _ in q.objects}
    matched = {j for q, record in zip(rows, packed, strict=True) for j, _, _ in aligned(q, record)}
    total = sum(len(x.entities) for x in docs)
    timing = dict(
        split=split,
        articles=len(docs),
        entities=total,
        lines=sum(len(x.lines) for x in docs),
        calls=len(rows),
        roles=len(shared),
        questions=total * len(shared),
        scores=len(rows) * len(shared),
        known_lines=sum(clean(" ".join(line)) in led for doc in docs for line in doc.lines),
        known_cases=sum(clean(x.sentence) in led for x in rows),
        token_count=sum(len(p.ids) for p in packed),
        clipped=sum(
            p.right.max() < len(q.sentence.rstrip()) for q, p in zip(rows, packed, strict=True)
        ),
        combinations=pairs,
        meeting=len(available),
        aligned=len(matched),
        encode=encoding,
    )
    print(timing, flush=True)
    records = []
    values = dict(shared=np.array(sorted(available)), aligned=np.array(sorted(matched)))
    for method in WRITERS:
        start = perf_counter()
        model = restore(method, "many")
        elapsed = perf_counter() - start
        options, counts, time = emit(model, rows, packed, shared)
        record = dict(writer=method, **timing, load=elapsed, **time)
        print(record, flush=True)
        records.append(record)
        for key, (x, y) in options.items():
            values[method + "_" + key + "_index"] = x
            values[method + "_" + key + "_margin"] = y
        values[method + "_fragments"] = counts
    np.savez_compressed(path(split), **values)
    write(f"edge_sentence_{split}_inputs", records)


def grades(split):
    if split not in ("dev", "test"):
        raise ValueError("Check split")
    ptr, raw = margins(split)
    shared = sorted(supported())
    docs = inputs(split)
    sizes = [len(q.entities) for q in docs]
    old = decisions("closed")
    options = []
    with np.load(path(split)) as f:
        for writer in WRITERS:
            cut = old[writer + "_many"].cut
            for key in ("free", "mentions"):
                name = writer + "_" + key
                options.append((name, f[name + "_index"], f[name + "_margin"], cut))
        options.append(
            (
                "document",
                np.flatnonzero(np.broadcast_to(np.isin(np.arange(96), shared), raw.shape)),
                raw[:, shared].astype("d").ravel(),
                -0.5,
            )
        )
        frags = {w + "_free": f[w + "_fragments"] for w in WRITERS}
        shared_pairs = f["shared"]
        aligned_pairs = f["aligned"]
    plans = {} if split == "dev" else json.loads(PLAN.read_text())
    output = []
    for version in VERSIONS:
        data = items(split, version)
        if any(len(gold(q)) == 0 for q in data):
            print("Document without labels", version, split)
        truth = addresses(docs, data, ptr)
        task = Inventory(sizes, truth, allowed=shared)
        positives = len(task.truth)
        together = int(np.isin(task.truth // 96, shared_pairs).sum())
        aligned = int(np.isin(task.truth // 96, aligned_pairs).sum())
        for name, ids, margin, base in options:
            plan_name = version + "." + name
            hit = matches(ids, task.truth)
            if split == "dev":
                # A cut below -100 must include every available option.
                if (margin <= -100).any():
                    raise ValueError("Check margin range")
                cut, _ = choose(margin, hit, positives, -100.0, 1000.0)
                plans[plan_name] = float(cut.price)
            for view, price in (("locked", base), ("tuned", plans[plan_name])):
                keys = ids[margin > price]
                metrics, _ = task.evaluate(keys)
                address = dict(fragments="", unlinked="", duplicates="")
                if name in frags:
                    fees, linked, targets = frags[name].T
                    active = fees > price
                    address = dict(
                        fragments=int(active.sum()),
                        unlinked=int(active.sum() - linked[active].sum()),
                        duplicates=int(targets[active].sum() - len(keys)),
                    )
                result = dict(
                    split=split,
                    version=version,
                    policy=name,
                    decision=view,
                    price=price,
                    together=together,
                    aligned=aligned,
                    possible=int(hit.sum()),
                    **address,
                    **{k: v for k, v in metrics.items() if k not in ("ign", "seen")},
                )
                output.append(result)
                print(version, name, view, round(price, 4), round(metrics["f1"], 6), flush=True)
    write(f"edge_sentence_{split}", output)
    if split == "dev":
        PLAN.write_text(json.dumps(plans, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    job, part = sys.argv[1:]
    {"write": prepare, "score": grades}[job](part)
