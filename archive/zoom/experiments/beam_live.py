"""Fresh retrieval from a supplied question and distractor pool to two actual title strings."""

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass

import numpy as np
from catboost import CatBoostClassifier
from sentencepiece import SentencePieceProcessor

from src.data import CACHE, OUT, RESULTS, key
from src.inspection_pairs import Policy, inspect

from .common import write


@dataclass(frozen=True)
class Request:
    question: str
    titles: list[str]
    sentences: list[list[str]]

    def lexical(self):
        return dict(
            q=self.question,
            titles=self.titles,
            docs=[" ".join(t.strip() for t in s) for s in self.sentences],
        )

    def beam(self):
        return [
            self.question.removesuffix("?"),
            *[a + "".join(b) for a, b in zip(self.titles, self.sentences, strict=True)],
        ]


def input_data(split, limit):
    import pyarrow.parquet as pq

    with (RESULTS / f"hot_{split}_ids.csv").open() as f:
        ids = [t["id"] for t in csv.DictReader(f)]
    order = sorted(range(len(ids)), key=lambda i: key("beam:" + split + ":" + str(i)))
    name = {v: i for i, v in enumerate(ids)}
    files = (
        [CACHE / "hotpot.parquet"]
        if split == "test"
        else [CACHE / f"hotpot_train{i}.parquet" for i in [0, 1]]
    )
    data = {}
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512, columns=["id", "question", "context"]
        ):
            select = [j for j, x in enumerate(batch.column("id").to_pylist()) if x in name]
            if not select:
                continue
            for d in batch.take(select).to_pylist():
                titles = d["context"]["title"]
                sents = d["context"]["sentences"]
                rank = sorted(range(len(titles)), key=lambda i: key(titles[i]))
                data[name[d["id"]]] = Request(
                    d["question"], [titles[i] for i in rank], [sents[i] for i in rank]
                )
    seen = set()
    use = []
    for i in order:
        h = " ".join(data[i].question.lower().split())
        if h in seen:
            continue
        seen.add(h)
        use.append(i)
        if len(use) == limit:
            break
    assert len(use) == limit
    return np.array(use), [data[j] for j in use]


class Encoded:
    """Lazy creation of model inputs. Cache tokens only within a single call."""

    def __init__(self, questions, tokenizer, net, batch=12):
        self.items = questions
        self.t = tokenizer
        self.net = net
        self.raw = {}
        self.batch = batch
        self.used = np.zeros((len(questions), 5), dtype="i8")
        self.elapsed = 0.0
        self.rounds = 0

    def sequence(self, i, j, k=-1):
        if i not in self.raw:
            self.raw[i] = self.t.encode(self.items[i].beam(), num_threads=1)
        src = self.raw[i]
        q = src[0]
        cap = 511 - (510 - len(q)) // 2
        head = [1, *q, *src[j + 1]][:cap]
        if k != -1:
            if k == j:
                raise ValueError("Repeated title")
            head = (head + src[k + 1])[:511]
        return head

    def run(self, groups, stage):
        if not groups:
            return np.zeros(0, dtype="f")
        now = time.perf_counter()
        seq = [self.sequence(*z) for z in groups]
        out = self.net.run(seq, stage, batch=self.batch)
        self.elapsed += time.perf_counter() - now
        self.rounds += 1
        for indices, codes in zip(groups, seq, strict=True):
            i = indices[0]
            self.used[i, 0] += 1
            self.used[i, 1] += len(codes)
        return out

    def search(self, asked, width):
        first = [(i, j) for i in asked for j in range(len(self.items[i].titles))]
        scores = self.run(first, 1)
        candidates = []
        start = 0
        for i in asked:
            n = len(self.items[i].titles)
            heads = np.argsort(-scores[start : start + n], kind="stable")[:width]
            start += n
            prev = set()
            for h in heads:
                prev.add(h)
                candidates.extend((i, h, t) for t in range(n) if t not in prev)
        logits = self.run(candidates, 2)
        best = {}
        for triplet, value in zip(candidates, logits, strict=True):
            i, a, b = triplet
            item = (-float(value), int(a), int(b))
            if i not in best or item < best[i]:
                best[i] = item
        return {i: z[1:] for i, z in best.items()}


def run_small(network, items, pairs, which, used, batch=32):
    from .pair_data import enc

    matrix = np.zeros((len(items), 4), "d")
    seq = []
    loc = []
    for i in which:
        z = items[i]
        ids = enc(z["q"], z["titles"], z["docs"], pairs[i], network.t)
        seq.extend(ids)
        loc.extend((i, j) for j in range(len(ids)))
        used[i, 2] += len(ids)
        used[i, 3] += sum(map(len, ids))
    length = np.array(list(map(len, seq)), int)
    order = np.argsort(length, kind="stable")
    for low in range(0, len(order), batch):
        take = order[low : low + batch]
        n = 8 * math.ceil(int(length[take[-1]]) / 8)
        x = np.full((len(take), n), network.pad, np.int32)
        for t, j in enumerate(take):
            x[t, : length[j]] = seq[j]
        for j, y in zip(take, network.predict(x).reshape(-1), strict=True):
            matrix[loc[j]] = y
    return matrix


def handle(questions, beam, small, lexical, tok, cfg, batch=12):
    from .pair_data import prep

    obj = Encoded(questions, tok, beam, batch)
    family = cfg["family"]
    par = cfg.get("config", {})
    n = len(questions)
    select = np.array([[0, 1]] * n, int)
    valid = np.array([len(q.titles) > 2 for q in questions])
    ok = np.flatnonzero(valid)
    asks = np.zeros(n, bool)
    width = 2
    if family in ("beam1", "beam2"):
        asks = valid
        width = int(family[-1])
    else:
        items = [q.lexical() for q in questions]
        plans = [prep(q, lexical) for q in items]
        count = np.array([len(v[0]) for v in plans])
        prior = np.full((n, 4), -1.0e6)
        pair_list = []
        for i, (base, ids) in enumerate(plans):
            prior[i, : count[i]] = base
            pair_list.append(ids)
            select[i] = ids[0]
        gap = prior[:, 0] - prior[:, 1]
        width = int(par.get("base", "beam2")[-1])

        def probe(rows, choices, rev):
            seq = []
            for i, j, r in zip(rows, choices, rev, strict=True):
                x, y = pair_list[i][j]
                seq.append((i, y, x) if r else (i, x, y))
            return obj.run(seq, 2)

        if family == "verify":

            def evaluate(rows, choices, rev):
                return probe(ok[rows], choices, rev)

            if len(ok):
                ans = inspect(prior[ok], count[ok], evaluate, Policy(**par))
                asks[ok] = ans.choice == 4
                for i, j in zip(ok, ans.choice, strict=True):
                    if j < 4:
                        select[i] = pair_list[i][j]
        elif family == "lead":
            queue = np.flatnonzero(valid & (gap < par["cut"]))
            obs = probe(queue, np.zeros(len(queue), int), np.zeros(len(queue), int))
            fail = queue[obs < par["limit"]]
            if par["kind"] == "reverse":
                rev = probe(fail, np.zeros(len(fail), int), np.ones(len(fail), int))
                fail = fail[rev < par["limit"]]
            asks[fail] = True
        elif family == "gap":
            asks = valid & (gap < par["cut"])
        elif family == "small":
            active = np.flatnonzero(valid & (gap < par["limit"]))
            corr = run_small(small, items, pair_list, active, obj.used)
            value = prior + corr
            for i in active:
                j, k = np.argsort(-value[i], kind="stable")[:2]
                select[i] = pair_list[i][j]
                asks[i] = value[i, j] - value[i, k] < par["cut"]
        elif family != "prior":
            raise ValueError(family)
    for i, pair in obj.search(np.flatnonzero(asks), width).items():
        select[i] = pair
    obj.used[:, 4] = asks
    output = [(q.titles[a], q.titles[b]) for q, (a, b) in zip(questions, select, strict=True)]
    return output, obj.used, obj.elapsed, obj.rounds


def policies():
    cfg = json.loads((OUT / "beam_rule.json").read_text())
    more = {k: dict(family=k) for k in ("beam2", "beam1", "prior")}
    more["small_gate"] = dict(family="small", config=dict(kind="small", cut=0.0, limit=5.0))
    return {**more, **cfg}


def run(split, limit, block, batch, methods, root):
    import mlx.core as mx

    from src.beam import Beam

    from .pair_net import model

    groups = policies()
    if not methods:
        methods = [
            "beam2",
            "beam1",
            "prior",
            "small_gate",
            "gap_near",
            "gap_economy",
            "small_near",
            "small_economy",
            "small_high",
            "lead_near",
            "verify_near",
            "verify_high",
            "verify_economy",
        ]
    assert all(t in groups for t in methods)
    order, data = input_data(split, limit)
    setup = []
    start = time.perf_counter()
    beam = Beam()
    tok = SentencePieceProcessor(model_file=str(CACHE / "beam/spm.model"))
    mx.synchronize()
    setup.append(
        dict(
            part="beam",
            seconds=time.perf_counter() - start,
            weight_bytes=sum(t.nbytes for t in beam.w.values()),
        )
    )
    start = time.perf_counter()
    small = model("fit")
    mx.synchronize()
    setup.append(
        dict(
            part="small",
            seconds=time.perf_counter() - start,
            weight_bytes=sum(t.nbytes for t in small.w.values()),
        )
    )
    start = time.perf_counter()
    lexical = CatBoostClassifier().load_model(str(OUT / "hot-links.cbm"))
    setup.append(
        dict(
            part="prior",
            seconds=time.perf_counter() - start,
            weight_bytes=(OUT / "hot-links.cbm").stat().st_size,
        )
    )
    warm = Request(
        "Which two names refer to the same river?",
        ["North", "South", "East", "West"],
        [[v + " is a river."] for v in "ABCD"],
    )
    launch = time.perf_counter()
    for tag in ("beam2", "small_gate", "verify_near"):
        opts = (
            groups[tag]
            if tag != "small_gate"
            else dict(family="small", config=dict(kind="small", limit=1.0e7, cut=0.0))
        )
        handle([warm], beam, small, lexical, tok, opts, batch)
    mx.synchronize()
    setup.append(dict(part="disjoint_warmup", seconds=time.perf_counter() - launch, weight_bytes=0))
    write(root + "_setup", setup)
    order_rng = np.random.default_rng(34915)
    records = []
    all_ids = {k: [] for k in methods}
    work = {k: [] for k in methods}
    start = time.perf_counter()
    for low in range(0, len(order), block):
        part = data[low : low + block]
        for slot, op in enumerate(order_rng.permutation(methods)):
            mx.synchronize()
            now = time.perf_counter()
            output, used, secs, rounds = handle(part, beam, small, lexical, tok, groups[op], batch)
            mx.synchronize()
            elapsed = time.perf_counter() - now
            addresses = [
                (q.titles.index(a), q.titles.index(b))
                for q, (a, b) in zip(part, output, strict=True)
            ]
            all_ids[op].extend(addresses)
            work[op].extend(used)
            records.append(
                dict(
                    block=low,
                    n=len(part),
                    slot=slot,
                    method=op,
                    seconds=elapsed,
                    beam_s=secs,
                    inputs=used[:, 0].sum(),
                    tokens=used[:, 1].sum(),
                    small=used[:, 2].sum(),
                    small_tokens=used[:, 3].sum(),
                    delegated=used[:, 4].sum(),
                    rounds=rounds,
                )
            )
            print(
                low,
                op,
                round(elapsed, 3),
                int(used[:, 0].sum()),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
        write(root + "_blocks", records)
        np.savez_compressed(
            RESULTS / (root + ".npz"),
            rows=order[: low + len(part)],
            method=methods,
            ids=np.asarray([all_ids[k] for k in methods]),
            costs=np.asarray([work[k] for k in methods]),
        )
    report(root, split)


def report(root, split):
    import pandas as pd

    from .beam_policy import paired

    with np.load(RESULTS / (root + ".npz")) as f:
        order = f["rows"]
        methods = f["method"].tolist()
        pairs = f["ids"]
        counts = f["costs"]
    with np.load(RESULTS / f"beam_rule_{split}.npz") as f:
        names = f["method"].tolist()
        saved = f["ids"][:, order]
        inputs = f["inputs"][:, order]
        tones = f["tokens"][:, order]
    with np.load(RESULTS / f"hot_{split}_predictions.npz") as f:
        label = f["y"][order]
    elapsed = pd.read_csv(RESULTS / (root + "_blocks.csv")).pivot(
        index="block", columns="method", values="seconds"
    )
    setup = pd.read_csv(RESULTS / (root + "_setup.csv")).set_index("part").seconds
    draw = np.random.default_rng(982).integers(len(elapsed), size=(4000, len(elapsed)))
    rows = []
    ratios = []
    mark = {}
    for i, k in enumerate(methods):
        v = np.take_along_axis(label, pairs[i], axis=1).sum(1)
        mark[k] = (v == 2).astype(int)
        times = elapsed[k].to_numpy()
        coat = 0 if k == "prior" else (0 if k == "small_gate" else setup.beam)
        coat += setup.prior if not k.startswith("beam") else 0
        coat += setup.small if k.startswith("small") else 0
        orig = names.index(k)
        wrong = (np.sort(saved[orig], 1) != np.sort(pairs[i], 1)).any(1)
        rows.append(
            dict(
                method=k,
                n=len(order),
                em=mark[k].mean(),
                pair_f1=v.mean() / 2,
                seconds=times.sum(),
                qps=len(order) / times.sum(),
                setup=coat,
                total_s=times.sum() + coat,
                beam_calls=counts[i, :, 0].mean(),
                beam_tokens=counts[i, :, 1].mean(),
                small_calls=counts[i, :, 2].mean(),
                small_tokens=counts[i, :, 3].mean(),
                delegated=counts[i, :, 4].mean(),
                changed=wrong.sum(),
                count_changes=(inputs[orig] != counts[i, :, 0]).sum(),
                length_changes=(tones[orig] != counts[i, :, 1]).sum(),
            )
        )
    for i, k in enumerate(methods):
        for j, b in enumerate(methods):
            if k == b:
                continue
            a = elapsed[b].to_numpy()
            v = elapsed[k].to_numpy()
            for phase in ("service", "with_load"):
                x, y = (0.0, 0.0) if phase == "service" else (rows[j]["setup"], rows[i]["setup"])
                lo, hi = np.quantile((a[draw].sum(1) + x) / (v[draw].sum(1) + y), [0.025, 0.975])
                ratios.append(
                    dict(
                        method=k,
                        baseline=b,
                        phase=phase,
                        ratio=(a.sum() + x) / (v.sum() + y),
                        time_lo=lo,
                        time_hi=hi,
                        **paired(mark[k] - mark[b]),
                    )
                )
    write(root, rows)
    write(root + "_diff", ratios)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["test", "tune"], default="test")
    p.add_argument("--n", type=int, default=384)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--methods", nargs="*")
    p.add_argument("--name", default="beam_live")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        report(args.name, args.split)
    else:
        run(args.split, args.n, args.block, args.batch, args.methods, args.name)
