"""Frozen support task on two editions. No raw questions or article text in released results."""

import hashlib
import sys
import zlib
from collections import Counter, defaultdict
from itertools import batched
from time import perf_counter

import numpy as np
import orjson
import pandas as pd

from src.data import RESULTS
from src.two_reader import charge, finish, infer, select_positions
from src.two_refine import OBSERVED
from src.two_scoring import components, digest, facts, grades, surface
from src.twowiki import HOME

from .common import write
from .two_bids import sample
from .two_config import arms
from .two_load import load
from .two_titles import tasks

TITLE_MODES = (
    "base",
    "direct",
    "threshold",
    "literal",
    "learned",
    "separate",
    "marginal",
    "all_edges",
    "quick",
    "anchored",
)


def title_predictions(reader, rows):
    return {name: reader.propose(rows, name) for name in TITLE_MODES}


def answers(panels, slow, active):
    return [
        finish(p, {i: values[i] for i in ids})
        for p, values, ids in zip(panels, slow, active, strict=True)
    ]


def reuse(reader, panels, reference, predictions):
    # The full downstream computation is a function of question, candidates and selected titles.
    # No prediction at an address depends on which title rule produced that same address set.
    diff = [i for i, (p, r) in enumerate(zip(panels, reference, strict=True)) if p.ids != r.ids]
    batch = [panels[i] for i in diff]
    active = [p.run("full", 0) for p in batch]
    slow = reader.review(batch, active)
    result = list(predictions)
    for i, value in zip(diff, answers(batch, slow, active), strict=True):
        result[i] = value
    return result


def compare_lines(reader, panels):
    active = [p.run("full", 0) for p in panels]
    addresses, _, base, current = reader.review(panels, active, record=True)
    order = {
        "learned": infer(reader.learned["combo"], current),
        "plain": infer(reader.learned["plain"], [x[:, :-OBSERVED] for x in current]),
        "lookup": infer(
            reader.learned["lookup"],
            [np.column_stack((x[:, : -OBSERVED - 6], x[:, -OBSERVED:])) for x in current],
        ),
        "vocab": infer(reader.learned["vocab"], [x[:, : -OBSERVED - 6] for x in current]),
        "initial": base,
    }
    order["best"] = order["learned"]
    predictions = {}
    for mode, logits in order.items():
        margin = 1e5 if mode == "best" else 1.0
        out = [{} for _ in panels]
        for (n, i, _), v in zip(addresses, logits, strict=True):
            out[n][i] = select_positions(v, margin)
        predictions[mode] = answers(panels, out, active)
    predictions["first"] = [frozenset((t, 0) for t in p.titles) for p in panels]
    for mode in ("linear", "fast"):
        reader.screen(panels, history=mode == "fast", learned=False)
        predictions[mode] = [finish(p, {}) for p in panels]
    return predictions


def propose(reader, configs, rows, capture=True):
    titles = title_predictions(reader, rows)
    primary = titles["learned"]
    output = compare_lines(reader, primary)
    for label, route in [("prior", "direct"), ("graph", "literal")]:
        output[label] = reuse(reader, titles[route], primary, output["learned"])
    panels = titles["quick"]
    reader.screen(panels, history=False, learned=False)
    output["quick_linear"] = [finish(p, {}) for p in panels]
    reader.screen(panels)
    active = [p.run("full", 0) for p in panels]
    slow = reader.review(panels, active)
    plain = reader.review(panels, active, mode="plain")
    output["quick_plain"] = answers(panels, plain, active)
    bills = {}
    for method, arm in configs.items():
        if arm.route != "quick" or method in output:
            continue
        paid = [p.run(arm.policy, arm.threshold) for p in panels]
        output[method] = answers(panels, slow, paid)
        bills[method] = [charge(p, ids) for p, ids in zip(panels, paid, strict=True)]
    if not configs.keys() <= output.keys():
        raise ValueError("Incomplete panel")
    return output, bills, titles, slow


def score_titles(q, key, plans):
    ref = {t for t, _ in key}
    records = {}
    for k, p in plans.items():
        names = set(p.titles)
        records[k] = dict(
            correct=int(names == ref),
            f1=2 * len(ref & names) / (len(ref) + len(names)),
            count=int(len(names) == len(ref)),
            nominees=len(names),
            edges=p.joins,
            review=int(p.joins > 0),
            early=int(p.easy),
            changed=int(names != set(plans["learned"].titles)),
            rescue=int(names == ref and set(plans["direct"].titles) != ref),
            loss=int(names != ref and set(plans["direct"].titles) == ref),
        )
    return records


def matrix(records):
    return {k: np.array([s[k] for s in records]) for k in records[0]}


def exposure(queries):
    source_ids = set(queries)
    trains = Counter(q.qid for q, _ in tasks("train") if q.qid in source_ids)
    other = Counter(q.qid for q, _ in tasks("probe") if q.qid in source_ids)
    controls = Counter(q.qid for q, _ in tasks("control") if q.qid in source_ids)
    own = Counter(queries)
    return dict(
        fitted=[trains[h] for h in queries],
        in_training=[trains[h] + other[h] + controls[h] for h in queries],
        repeated=[own[h] for h in queries],
    )


def main(release, split="dev", limit=None):
    if split not in ("dev", "probe"):
        raise ValueError(split)
    configs = arms(release)
    reader, _ = load(release, complete=True)
    records, keys, ids, bids = [], [], [], []
    tables, placements, work, labels = (defaultdict(list) for _ in range(4))
    archive = []
    tick = perf_counter()
    for i, batch in enumerate(batched(tasks(split, limit, release), 128)):
        qs = [q for q, _ in batch]
        output, costs, nominations, expensive = propose(reader, configs, qs)
        for h, (q, key) in enumerate(batch):
            plans = {k: t[h] for k, t in nominations.items()}
            table = surface(q)
            keys.append(key)
            ids.append(q.qid)
            records.append(facts(q, table, key, reader.memory.entries))
            for method, v in score_titles(q, key, plans).items():
                placements[method].append(v)
            for k, proposals in output.items():
                answer = proposals[h]
                tables[k].append(grades(table, answer, key))
                labels[k].append(digest(answer))
            for k, receipts in costs.items():
                work[k].append(receipts[h])
            bids.append(sample(plans["quick"], expensive[h], key))
            archive.append(
                dict(
                    q=q.qid,
                    support=sorted(output["learned"][h]),
                    adaptive=sorted(output["joint"][h]),
                    plain=sorted(output["plain"][h]),
                    selected={k: list(y.titles) for k, y in plans.items()},
                )
            )
        if i % 10 == 0:
            print(split, release, i, len(keys), round(perf_counter() - tick, 3), flush=True)
    if split == "probe":
        print(release, len(keys), pd.DataFrame(tables["learned"]).mean(), flush=True)
        return
    if limit is not None:
        raise ValueError("Do not grade a development subset")
    base = f"twowiki_{release}"
    meta = pd.DataFrame(records)
    meta["component"] = components(keys)
    for key, values in exposure(ids).items():
        meta[key] = values
    meta.to_csv(RESULTS / f"{base}_cases.csv", index=False)
    data = {}
    for directory, panels in [("score", tables), ("source", placements), ("work", work)]:
        summary = []
        for k, cases in panels.items():
            df = pd.DataFrame(cases)
            for name in df:
                data[f"{directory}/{k}/{name}"] = df[name].to_numpy()
            r = df.sum() if directory == "work" else df.mean()
            summary.append(dict(method=k, n=len(df), **r.to_dict()))
        write(base + "_" + directory, summary)
        if directory == "score":
            print(pd.DataFrame(summary).round(6).to_string(index=False), flush=True)
    for k, s in matrix(bids).items():
        data["budget/" + k] = s
    np.savez_compressed(RESULTS / f"{base}_metrics.npz", **data)
    write(
        base + "_signatures",
        [
            dict(method=k, n=len(tab), sha256=hashlib.sha256("".join(tab).encode()).hexdigest())
            for k, tab in labels.items()
        ],
    )
    np.savez_compressed(
        HOME / f"predicted-{release}.npz", **{k: np.array(x) for k, x in labels.items()}
    )
    path = HOME / f"answers-{release}.zlib"
    path.write_bytes(zlib.compress(orjson.dumps(archive), 6))
    print("ready", release, len(meta), round(perf_counter() - tick, 3), flush=True)


if __name__ == "__main__":
    for version in sys.argv[1:]:
        if version == "smoke":
            for rel in ("apr", "dec"):
                main(rel, "probe", 384)
        elif version in ("apr", "dec"):
            main(version)
        else:
            raise ValueError(version)
