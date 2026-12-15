"""Transfer the frozen HotpotQA systems to the supplied-pool 2-hop MuSiQue task."""

import argparse
import json
import time

import numpy as np

from src.data import CACHE, RESULTS, key
from src.duet import resolve

from .beam_live import Encoded, Request, run_small
from .beam_policy import Data, paired
from .common import write
from .duet_scores import PRICE
from .fetch import download, sha
from .guard_eval import METHODS, replay, settings
from .guard_live import lexical, tokenizer

URI = "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl"
DIGEST = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
ROOT = CACHE / "beam"
NAME = "musique"


def raw():
    path = download(URI, CACHE / (NAME + ".jsonl"))
    if sha(path) != DIGEST:
        raise ValueError("Invalid source checksum")
    for line in path.read_bytes().splitlines():
        p = json.loads(line)
        if p["id"].startswith("2hop"):
            parts = sorted(
                p["paragraphs"], key=lambda w: (key(w["title"]), key(w["paragraph_text"]))
            )
            yield p["question"], parts


def requests():
    return [
        Request(q, [z["title"] for z in v], [[z["paragraph_text"]] for z in v]) for q, v in raw()
    ]


def prepare():
    from .pair_data import prep

    qs = requests()
    n = np.array([len(z.titles) for z in qs])
    assert len(n) == 1252 and set(n) == {19, 20}
    clf = lexical()
    before = time.perf_counter()
    plans = [prep(z.lexical(), clf) for z in qs]
    priors = np.stack([z[0] for z in plans])
    pairs = np.stack([z[1] for z in plans])
    assert pairs.shape == (len(n), 4, 2) and (priors[:, 1:] <= priors[:, :-1]).all()
    np.savez_compressed(RESULTS / (NAME + "_prior.npz"), ids=pairs, prior=priors, n=n)
    elapsed = time.perf_counter() - before
    print(len(qs), len({x.question for x in qs}), elapsed)
    write(
        NAME + "_index",
        [
            dict(
                rows=len(qs),
                n=n.mean(),
                max_n=n.max(),
                duplicate_titles=sum(len(set(x.titles)) != len(x.titles) for x in qs),
                seconds=elapsed,
            )
        ],
    )


def infer(block=64):
    from src.beam import Beam

    from .pair_data import enc
    from .pair_net import model

    with np.load(RESULTS / (NAME + "_prior.npz")) as f:
        ids, n = f["ids"], f["n"]
    qs = requests()
    all_items = [q.lexical() for q in qs]
    path = ROOT / (NAME + "_raw.npz")
    if path.exists():
        with np.load(path) as d:
            first = d["first"]
            second = d["second"]
            t1 = d["t1"]
            t2 = d["t2"]
            small = d["small"]
            tiny = d["tiny"]
            logs = d["logs"].tolist()
    else:
        first = np.full((len(n), 20), -np.inf, "f")
        second = np.full((len(n), 20, 20), -np.inf, "f")
        t1 = np.zeros(first.shape, "i")
        t2 = np.zeros(second.shape, "i")
        small = np.zeros((len(n), 4), "d")
        tiny = np.zeros((len(n), 4), int)
        logs = []
    start = sum(int(z[1]) for z in logs)
    beam = Beam()
    tok = tokenizer()
    little = model("fit")
    for left in range(start, len(n), block):
        right = min(len(n), left + block)
        rows = range(left, right)
        now = time.perf_counter()
        obj = Encoded(qs, tok, beam, 12)
        part = run_small(little, all_items, ids, rows, obj.used)
        small[left:right] = part[left:right]
        for i in rows:
            x = all_items[i]
            tiny[i] = list(map(len, enc(x["q"], x["titles"], x["docs"], ids[i], little.t)))
        assert np.array_equal(tiny[left:right].sum(1), obj.used[left:right, 3])
        sm_time = time.perf_counter() - now
        groups = [(i, j) for i in rows for j in range(n[i])]
        now = time.perf_counter()
        vals = obj.run(groups, 1)
        for (i, j), v in zip(groups, vals, strict=True):
            first[i, j] = v
            t1[i, j] = len(obj.sequence(i, j))
        t_first = time.perf_counter() - now
        groups = []
        for i in rows:
            previous = set()
            for h in np.argsort(-first[i], kind="stable")[:2]:
                previous.add(h)
                groups.extend((i, h, r) for r in range(n[i]) if r not in previous)
        common = len(groups)
        tried = set(groups)
        for i in rows:
            for a, b in ids[i]:
                for j, k in [(a, b), (b, a)]:
                    if (i, j, k) not in tried:
                        groups.append((i, j, k))
                        tried.add((i, j, k))
        now = time.perf_counter()
        vals = obj.run(groups, 2)
        for (i, j, k), v in zip(groups, vals, strict=True):
            second[i, j, k] = v
            t2[i, j, k] = len(obj.sequence(i, j, k))
        assert np.array_equal((t1.sum(1) + t2.sum((1, 2)))[left:right], obj.used[left:right, 1])
        logs.append(
            [
                left,
                right - left,
                sm_time,
                t_first,
                time.perf_counter() - now,
                common,
                len(groups) - common,
            ]
        )
        print(left, right, round(sm_time, 2), round(t_first, 2), round(logs[-1][4], 2), flush=True)
        dst = path.with_suffix(".next.npz")
        np.savez(dst, first=first, second=second, t1=t1, t2=t2, small=small, tiny=tiny, logs=logs)
        dst.replace(path)
    np.savez_compressed(
        RESULTS / (NAME + "_scores.npz"),
        first=first,
        second=second,
        t1=t1,
        t2=t2,
        small=small,
        tiny=tiny,
        logs=logs,
    )
    write(
        NAME + "_measure",
        [
            dict(
                zip(
                    ["start", "count", "small_s", "first_s", "union_s", "beam_pairs", "extra"],
                    row,
                    strict=True,
                )
            )
            for row in logs
        ],
    )


class Other(Data):
    def __init__(self):
        with np.load(RESULTS / (NAME + "_prior.npz")) as f:
            self.ids = f["ids"]
            self.prior = f["prior"]
            n = self.n = f["n"]
        with np.load(RESULTS / (NAME + "_scores.npz")) as f:
            a = self.one = f["first"].astype("d")
            self.small = f["small"]
            self.tiny = f["tiny"]
            self.tokens1 = f["t1"]
            b = f["second"].astype("d")
            t = f["t2"]
        i = self.i = np.arange(len(n))
        self.eligible = n > 2
        self.width = np.full(len(n), 4)
        self.pair = self.prior + self.small
        self.rank = np.argsort(-a, axis=1, kind="stable")
        self.first = self.rank[:, :2]
        head = self.head = self.first[:, 0]
        self.beam1 = np.column_stack([head, b[i, head].argmax(1)])
        allowed = np.zeros_like(b, bool)
        allowed[i, head] = True
        alt = self.first[:, 1]
        allowed[i, alt] = True
        allowed[i, alt, head] = False
        allowed &= np.isfinite(b)
        assert np.array_equal(allowed.sum((1, 2)), 2 * n - 3)
        self.two = np.where(allowed, b, -np.inf)
        self.tokens2 = t * allowed
        self.beam2 = np.column_stack(
            np.unravel_index(self.two.reshape(len(n), -1).argmax(1), (20, 20))
        )
        self.single_inputs = 2 * n - 1
        self.full_inputs = 3 * n - 3
        self.single_tokens = self.tokens1.sum(1) + self.tokens2[i, head].sum(1)
        self.full_tokens = self.tokens1.sum(1) + self.tokens2.sum((1, 2))
        seq = np.stack([self.ids, self.ids[..., ::-1]], axis=2)
        self.lead = seq[..., 0]
        index = (i[:, None, None], self.lead, seq[..., 1])
        self.obs = b[index]
        self.bytes = t[index]
        self.common = allowed[index]
        assert np.isfinite(self.obs).all() and (self.bytes > 0).all()
        self.y = np.zeros_like(a, int)
        for j, (_, p) in enumerate(raw()):
            self.y[j, : len(p)] = [int(x["is_supporting"]) for x in p]
        assert (self.y.sum(1) == 2).all()
        self.limit = (self.y[i[:, None, None], self.ids].sum(2) == 2).any(1)


def evaluate(d):
    i = d.i
    params = settings()
    _, old, rule = params
    opt = resolve(
        d.prior,
        d.width,
        lambda rows, j: d.small[rows, j],
        lambda rows, j, k: d.obs[rows, j, k],
        rule,
    )
    base, c_b, _ = replay(d, "both_strict", params)
    ref = (d.compare(d.beam2) == 2).astype(int)
    off = ~d.limit
    early, c_a, _ = replay(d, "verify_high", params)
    protect = off & (d.compare(early) == 2)
    assert (ref[protect] == 1).all()
    lines = []
    later = []
    marks = {}

    def add(name, pairs, cost, small=0, inputs=0):
        hits = d.compare(pairs)
        h = (hits == 2).astype(int)
        marks[name] = h
        tok = np.mean(cost)
        aux = np.mean(small)
        price = tok + aux * PRICE
        assert np.all(pairs[:, 0] != pairs[:, 1])
        lines.append(
            dict(
                method=name,
                n=len(i),
                correct=h.sum(),
                em=h.mean(),
                recall=hits.mean() / 2,
                large=tok,
                small=aux,
                inputs=np.mean(inputs),
                price=price,
                ratio=d.full_tokens.mean() / price if price else np.nan,
                changes=(np.sort(pairs, 1) != np.sort(d.beam2, 1)).any(1).sum(),
                protect=protect.sum(),
                protected_loss=(h[protect] == 0).sum(),
                **paired(h - ref),
            )
        )
        for k, m in [
            ("off", off),
            ("inside", ~off),
            ("first_correct", d.y[i, d.head] == 1),
            ("first_wrong", d.y[i, d.head] == 0),
        ]:
            if m.any():
                later.append(
                    dict(
                        method=name,
                        group=k,
                        n=m.sum(),
                        correct=h[m].sum(),
                        em=h[m].mean(),
                        large=np.broadcast_to(cost, len(i))[m].mean(),
                        **paired(h[m] - ref[m]),
                    )
                )

    for name in METHODS:
        ids, c, _ = replay(d, name, params)
        add(name, ids, c[:, 1], c[:, 3], c[:, 0])
    add("lexical", d.ids[:, 0], 0)
    add("small_only", d.ids[i, d.pair.argmax(1)], 0, d.tiny.sum(1))
    add("first_two", d.first, d.tokens1.sum(1), inputs=d.n)
    for k in (1, 2, 4):
        w = d.fixed(k=k, both=True)
        add("fixed_" + str(k), w.ids, w.tokens, inputs=w.inputs)
    wide_out = ~np.all(np.sort(d.ids, axis=2) == np.sort(d.beam2, axis=1)[:, None, :], axis=2).any(
        1
    )

    def change(name, ask, lift=False):
        a = ask & wide_out if lift else ask
        pred = np.where(a[:, None], d.beam2, base)
        narrow = (~ask) & (opt.selected == 4)
        reuse = d.common & (
            ask[:, None, None] | (narrow[:, None, None] & (d.lead == d.head[:, None, None]))
        )
        fresh = opt.big & ~reuse
        toks = (d.bytes * fresh).sum((1, 2)) + d.full_tokens * ask + d.single_tokens * narrow
        count = fresh.sum((1, 2)) + d.full_inputs * ask + d.single_inputs * narrow
        if not lift:
            need_first = ~(narrow | ask)
            toks += d.tokens1.sum(1) * need_first
            count += d.n * need_first
        add(name, pred, toks, c_b[:, 3], count)

    lower = d.prior + np.where(opt.big[:, :, 0], old.adjust(d.obs[:, :, 0]), -old.cap)
    change("proof_0", lower.max(1) < old.outside, True)
    assert not lines[-1]["protected_loss"]
    assert np.array_equal(c_a[:, 4].astype(bool) & off & ref.astype(bool), protect)
    assert not lines[METHODS.index("earlier")]["protected_loss"]
    change("agree_one", ~(base == d.head[:, None]).any(1))
    change("agree_two", (np.sort(base, 1) != np.sort(d.first, 1)).any(1))
    lead = d.one[i, d.rank[:, 1]] - d.one[i, d.rank[:, 2]]
    scores = d.two[i[:, None], d.head[:, None], d.rank[:, 1:]]
    cost = d.tokens2[i[:, None], d.head[:, None], d.rank[:, 1:]]

    def take(name, cap):
        ok = np.arange(scores.shape[1])[None, :] < cap[:, None]
        j = np.where(ok, scores, -np.inf).argmax(1) + 1
        z = np.column_stack([d.head, d.rank[i, j]])
        add(name, z, d.tokens1.sum(1) + (cost * ok).sum(1), inputs=d.n + cap)

    for k in (1, 2, 4, 8):
        take(f"beam1_at_{k}", np.full(len(i), k))
    for thresh in (0, 3, 5):
        fail = lead < thresh
        add(
            f"gap_{thresh}",
            np.where(fail[:, None], d.beam2, d.first),
            np.where(fail, d.full_tokens, d.tokens1.sum(1)),
            inputs=np.where(fail, d.full_inputs, d.n),
        )
        mask = scores >= thresh
        cap = np.where(mask.any(1), mask.argmax(1) + 1, d.n - 1)
        take(f"accept_{thresh}", cap)
    write(NAME, lines)
    write(NAME + "_slices", later)
    write(
        NAME + "_diff",
        [
            dict(method=k, baseline=m, **paired(x - y))
            for k, x in marks.items()
            for m, y in marks.items()
            if k != m
        ],
    )
    for a0 in lines:
        print(
            a0["method"],
            a0["correct"],
            round(a0["em"], 4),
            round(a0["price"], 2),
            round(a0["ratio"], 2),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", choices=["prepare", "infer", "eval"])
    opt = p.parse_args()
    for task in opt.jobs:
        if task == "prepare":
            prepare()
        elif task == "infer":
            infer()
        else:
            evaluate(Other())
