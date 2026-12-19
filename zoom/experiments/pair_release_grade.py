"""Re-score the authors' immutable lists before binding the historical local policies."""

import hashlib
import sys
from itertools import chain

import numpy as np
import orjson
import pyarrow.parquet as pq

from src.pair_release import (
    CACHE,
    OUT,
    PRIMARY,
    PRIVATE,
    emit,
    equality,
    freeze,
    key,
    labels,
    lookup,
    order,
    read,
    require,
    scores,
)
from src.velocity_store import check_seals

from .pair_release_source import receipts


def hotpot():
    first = orjson.loads((PRIVATE / "distractor.json").read_bytes())
    second = orjson.loads((PRIVATE / "distractor2.json").read_bytes())
    require(first == second and len(first) == 7405, "Original versions differ")
    del second
    source = {r["_id"]: r for r in first}
    require(len(source) == 7405)
    y = lookup((PRIVATE / "hotpot.json").read_bytes())
    require(set(y) == set(source))
    queries = []
    raw = []
    flag = []
    ids = []
    for batch in pq.ParquetFile(CACHE / "hotpot.parquet").iter_batches(
        batch_size=160, columns=["id", "context", "supporting_facts", "question", "type"]
    ):
        for row in batch.to_pylist():
            name = row["id"]
            original = source.pop(name)
            titles, text = zip(*original["context"], strict=True)
            require(row["context"] == {"title": list(titles), "sentences": list(text)}, name)
            require(len(set(titles)) == len(titles) and row["question"] == original["question"])
            gold = {s[0] for s in original["supporting_facts"]}
            require(gold == set(row["supporting_facts"]["title"]) and len(gold) == 2)
            loc = [titles.index(t) for t in sorted(gold)]
            g, p, h = order(titles, loc, y[name], key)
            require(len(g) == 2)
            raw.append((len(titles), g, p, h))
            ids.append(name)
            flag.append({"bridge": 0, "comparison": 1}[row["type"]])
            queries.append(row["question"])
    require(not source and len(raw) == 7405)
    # Verify original row order independently of candidate order.
    saved = read("hot_test_ids")
    for named, q, item, r in zip(ids, queries, raw, saved, strict=True):
        require((r["id"], r["qhash"], int(r["n"])) == (named, key(q), item[0]))
    trained = set(
        r["qhash"]
        for r in chain.from_iterable(
            read("hot_" + s + "_ids") for s in ("fit", "tune", "hold", "residual")
        )
    )
    shared = np.array([key(q) in trained for q in queries])
    return raw, queries, dict(category=np.array(flag, "u1"), train_shared=shared)


def musique():
    y = lookup((PRIVATE / "musique.json").read_bytes())
    require(len(y) == 2417)
    queries, raw, all_items = [], [], []
    for line in (CACHE / "musique.jsonl").read_bytes().splitlines():
        row = orjson.loads(line)
        name = row["id"]
        pred = y.pop(name)
        hops = int(name[0])
        paragraphs = row["paragraphs"]
        require(row["answerable"] and hops in (2, 3, 4))
        require(all(p["idx"] == j for j, p in enumerate(paragraphs)))
        targets = [p["idx"] for p in paragraphs if p["is_supporting"]]
        data = [(p["title"], p["paragraph_text"]) for p in paragraphs]
        require(len(data) == len(set(data)) and len(targets) == hops)
        g, p, h = order(data, targets, pred, lambda z: (key(z[0]), key(z[1])))
        titles = [z[0] for z in data]
        gold_titles = {titles[k] for k in targets}
        predicted_titles = {titles[k] for k in pred}
        common = len(gold_titles & predicted_titles)
        all_items.append(
            [
                hops,
                h,
                len(gold_titles),
                len(predicted_titles),
                common,
                int(len(titles) != len(set(titles))),
            ]
        )
        if hops == 2:
            raw.append((len(data), g, p, h))
            queries.append(row["question"])
    require(not y and len(raw) == 1252)
    return raw, queries, dict(whole=np.array(all_items, "u1"))


def regrade(name, raw, questions, extra, private):
    n = len(raw)
    size, gold, other, check = [np.asarray(c) for c in zip(*raw, strict=True)]
    small = CACHE / "joint-pair-test.npz" if name == "test" else OUT / "musique_prior.npz"
    private.add(small)
    with np.load(small, allow_pickle=False) as f:
        if name == "test":
            top = f["pairs"]
            length = f["lengths"]
        else:
            top = f["ids"]
            length = np.full(n, 4)
        valid = np.arange(4)[None, :] < length[:, None]
        require((length >= 1).all() and (length <= 4).all())
        slots = np.where(valid[:, :, None], top, top[:, :1])
        value = scores(slots.transpose(1, 0, 2), gold, size).T
        if name == "test":
            require(np.array_equal(value[valid], f["hits"][valid]))
        best = np.where(valid, value, 0).max(1)
    if name == "test":
        mark = OUT / "hot_test_predictions.npz"
        private.add(mark)
        with np.load(mark, allow_pickle=False) as f:
            require(np.array_equal(f["n"], size))
            loc = np.zeros_like(f["y"])
            loc[np.arange(n)[:, None], gold] = 1
            require(np.array_equal(loc, f["y"]))
    archive = OUT / f"ticket_{name}.npz"
    private.add(archive)
    with np.load(archive, allow_pickle=False) as f:
        methods = list(f["method"])
        paid = f["costs"]
        stage = f["stage"]
        idx = f["ids"]
    require(idx.shape == (81, n, 2) and len(methods) == len(set(methods)) == 81)
    require(stage.shape == (81, n) and paid.shape == (81, n, 5))
    joined = np.concatenate((idx, other[None]))
    hit = scores(joined, gold, size)
    require(np.array_equal(hit[-1], check))
    e = equality(joined)
    refs = {r["method"]: r for r in read(f"ticket_{name}")}
    require(set(refs) == set(methods))
    for j, k in enumerate(methods):
        v = refs[k]
        yes = hit[j] == 2
        require(int(v["correct"]) == int(yes.sum()) and int(v["tail"]) == int((best < 2).sum()))
        require(int(v["tail_correct"]) == int(yes[best < 2].sum()))
        need = (stage[j] == 1) | (stage[j] == 2)
        require(int(v["mistakes"]) == int(np.sum(need & ~yes)))
        require(abs(float(v["hits"]) - hit[j].mean() / 2) < 1e-12)
        require(abs(float(v["em"]) - yes.mean()) < 1e-12)
        require(abs(float(v["early"]) - need.mean()) < 1e-12)
        for col, s in enumerate(("calls", "tokens", "small", "small_tokens", "search")):
            require(abs(float(v[s]) - paid[j, :, col].mean()) < 1e-10)
    if name == "test":
        extra.update(live(idx, methods, paid, questions, private))
    main = methods.index(PRIMARY)
    extra.update(
        choice=e,
        correct=hit,
        initial=best,
        which=stage[main].astype("u1"),
        cluster=labels(questions),
        candidates=size.astype("u1"),
    )
    return methods, {name + "_" + k: v for k, v in extra.items()}


def live(idx, methods, paid, questions, private):
    path = OUT / "ticket_live.npz"
    private.add(path)
    with np.load(path, allow_pickle=False) as t:
        seq = t["rows"]
        names = t["method"]
        pred = t["ids"]
        cost = t["costs"]
    seen = set()
    order0 = []
    for i in sorted(range(len(questions)), key=lambda i: key("beam:test:" + str(i))):
        q = " ".join(questions[i].lower().split())
        if q not in seen:
            order0.append(i)
            seen.add(q)
    require(np.array_equal(seq, order0[768:1536]) and len(set(seq)) == 768)
    require(len(names) == len(set(names)) == 9)
    for j, k in enumerate(names):
        r = methods.index(k)
        require(np.array_equal(np.sort(pred[j], axis=1), np.sort(idx[r, seq], axis=1)))
        require(np.array_equal(cost[j], paid[r, seq]))
    ledger = read("ticket_live_blocks")
    require(len(ledger) == 216)
    for r in ledger:
        j = list(names).index(r["method"])
        i = int(r["block"])
        actual = cost[j, i : i + 32].sum(0)
        charge = [int(r[k]) for k in ("calls", "tokens", "tiny", "tiny_tokens", "delegate")]
        require(np.array_equal(actual, charge))
    return dict(live_seq=seq.astype("u2"), live_methods=names)


def run(action):
    require(action in ("export", "verify"))
    check_seals(
        "PAIR-RELEASE-PLAN",
        "PAIR-RELEASE-SOURCE-CODE",
        "PAIR-RELEASE-SOURCES",
        "PAIR-RELEASE-GRADE-CODE",
    )
    if action == "verify":
        check_seals("PAIR-RELEASE-GRADE")
    emit("sources", receipts(), "verify")
    private = set()
    bank = {}
    for name, get in (
        [("test", hotpot), ("musique", musique)]
        if action == "export"
        else [("musique", musique), ("test", hotpot)]
    ):
        raw, q, more = get()
        names, parts = regrade(name, raw, q, more, private)
        require("methods" not in bank or np.array_equal(bank["methods"], names))
        bank["methods"] = np.asarray(names)
        bank.update(parts)
        print(action, name, len(q), len(names), "roster checked", flush=True)
    for s in ("test", "tune", "fit", "hold", "residual"):
        private.add(OUT / f"hot_{s}_ids.csv")
    inputs = [
        dict(file=f.name, size=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        for f in sorted(private)
    ]
    freeze(bank, action)
    emit("local_inputs", inputs, action)


if __name__ == "__main__":
    run(*sys.argv[1:])
