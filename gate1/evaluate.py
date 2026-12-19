"""Restore sealed records, then score. Keep only group-level sufficient statistics."""

import argparse
import json
from collections import Counter
from itertools import combinations

import numpy as np
from accuracy import compare, high_accuracy
from budget import cap_for
from common import BOOK_CAPS, BOOKS, CACHE, OUTPUT, PERCENTS, TASKS, save_json, verify
from fit import dictionaries, log_path, record_path
from hidden import READER, trajectory_path
from interpreter import Response, answer, decode
from isolation import isolated
from novels import evaluation, targets
from record import Payload
from stories import group_ids, parse, questions, text

NOVEL_RIVALS = (
    "mean",
    "affine",
    "reduced",
    "sample_quant",
    "cluster",
    "kv_svd",
    "refit",
    "kv",
    "tanh",
    "sine",
)
SEMANTIC_RIVALS = ("mean", "scalar", "svd", "local_vq", "shared_vq", "tanh", "sine")
MODES = ("drive", "no_space", "no_feedback")
SCORES = CACHE / "scores"


def wire_for(name, cap, method):
    actual = "flow" if method in MODES else method
    detail = json.loads(log_path(name, cap, actual).read_text())
    path = verify(record_path(name, cap, actual), detail["sha256"])
    data = path.read_bytes()
    assert len(data) == cap and detail["used"] == Payload(data).used
    return data


def restore_case(panel, cap, method, **kwargs):
    wire = wire_for(panel, cap, method)
    z, pred, inputs = isolated(wire, mode=method if method in MODES else "full", **kwargs)
    return z, pred, inputs


def grouped_ssq(x, starts):
    per = np.einsum("ijk,ijk->i", x, x)
    return np.add.reduceat(per, starts[:-1])


def paired_ssq(items, starts):
    return sum(grouped_ssq(a - b, starts) for a, b in combinations(items, 2))


def packed(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with part.open("wb") as file:
        np.savez(file, **arrays)
    part.replace(path)


def attention_panel(cap):
    q, starts, strata = evaluation()
    y = [targets(b, "test") for b in BOOKS]
    centers = [targets(b, "train").mean(axis=0) for b in BOOKS]
    denominator = np.stack([grouped_ssq(t, starts) for t in y])
    centered = np.stack([grouped_ssq(t - m, starts) for t, m in zip(y, centers, strict=True)])
    delta = paired_ssq(y, starts)
    packed(
        SCORES / f"novel-{cap}-target.npz",
        energy=denominator,
        centered=centered,
        differences=delta,
        strata=strata,
    )
    for method in ("flow", *MODES, *NOVEL_RIVALS):
        path = SCORES / f"novel-{cap}-{method}.npz"
        if path.exists():
            continue
        residual, inputs = [], []
        for book, t in zip(BOOKS, y, strict=True):
            z, pred, declared = restore_case(f"novel-{book}", cap, method, q=q)
            assert not pred and z.shape == t.shape
            inputs.append(declared)
            residual.append(z - t)
        packed(
            path,
            error=np.stack([grouped_ssq(r, starts) for r in residual]),
            differences=paired_ssq(residual, starts),
            inputs=json.dumps(inputs),
        )
        print("restored", cap, method, flush=True)


def numerical_attention(cap):
    q, starts, _ = evaluation()
    residual = []
    for book in BOOKS:
        wire = wire_for(f"novel-{book}", cap, "flow")
        z, _, _ = isolated(wire, q=q)
        ref = high_accuracy(wire, q)
        info = compare(z, ref)
        info.update({"panel": f"novel-{book}", "cap": cap, "rows": len(q)})
        save_json(SCORES / f"accuracy-novel-{book}-{cap}.json", info)
        residual.append(ref - targets(book, "test"))
        print("verified", book, cap, flush=True)
    packed(
        SCORES / f"novel-{cap}-reference.npz",
        error=np.stack([grouped_ssq(r, starts) for r in residual]),
        differences=paired_ssq(residual, starts),
        inputs="[]",
    )


def score_facts(facts, truth, qs, pred):
    """Report unfiltered answer scores and stronger proof checks separately."""
    if len(pred) != len(qs) or len(truth) != len(facts):
        raise ValueError("Missing queries or facts")
    values = []
    for q, r in zip(qs, pred, strict=True):
        if any(not 0 <= i < q.prefix for i in r.evidence):
            raise ValueError("Invalid trace")
        correct = bool(r.answer) and r.answer == q.answer
        same = set(r.evidence) == set(q.support)
        verified = same and all(facts[i] == truth[i] for i in r.evidence)
        values.append([correct, bool(r.answer), same, correct and verified])
    return np.array(values, dtype=np.int64)


def group_semantic(z, target, ids, facts, truth, qs, pred):
    metric = score_facts(facts, truth, qs, pred)
    group = np.array([q.story for q in qs])

    def by_question(v):
        return np.bincount(group, weights=v, minlength=200)

    def by_statement(v):
        return np.bincount(ids, weights=v, minlength=200)

    return {
        "error": by_statement(np.sum((z - target) ** 2, axis=1)),
        "energy": by_statement(np.sum(target**2, axis=1)),
        "statements": by_statement(np.ones(len(z))),
        "fact_match": by_statement([g == f for g, f in zip(facts, truth, strict=True)]),
        "questions": by_question(np.ones(len(qs))),
        "correct": by_question(metric[:, 0]),
        "attempts": by_question(metric[:, 1]),
        "same_support": by_question(metric[:, 2]),
        "verified": by_question(metric[:, 3]),
        "negative": by_question([truth[q.support[0]].verb == "deny" for q in qs]),
        "negative_correct": by_question(
            metric[:, 0] * np.array([truth[q.support[0]].verb == "deny" for q in qs])
        ),
        "yes": by_question([q.answer == "yes" for q in qs]),
        "yes_correct": by_question(metric[:, 0] * np.array([q.answer == "yes" for q in qs])),
    }


def predict(facts, qs):
    return [answer(facts, q.question, q.prefix) for q in qs]


def no_text(task, qs):
    """A question-only empirical prior. Report separately. It supplies no proof."""

    def pattern(q):
        words = q.split()
        return tuple(words[:2] if words[0] in ("Who", "What") else words[:1])

    counts = {}
    for q in questions(task, "train"):
        counts.setdefault(pattern(q.question), Counter())[q.answer] += 1
    return [Response(counts[pattern(q.question)].most_common(1)[0][0]) for q in qs]


def developer_control(z, target, ids, truth, decoder, qs, task, method):
    """Controls with full evaluator information. None are eligible compressed rivals."""
    facts = decode(z, decoder)
    if method == "literal":
        facts = truth
    if method == "prior":
        facts = [None] * len(truth)
    pred = no_text(task, qs) if method == "prior" else predict(facts, qs)
    return group_semantic(z, target, ids, facts, truth, qs, pred)


def semantic_panel(task, rates):
    shared = json.loads((OUTPUT / "shared.json").read_text())
    decoder = np.load(verify(READER, shared["reader.npy"]["sha256"]))
    hashes = json.loads((OUTPUT / "states-test.json").read_text())
    target = np.load(verify(trajectory_path(task, "test"), hashes[str(task)]["sha256"]))
    ids = group_ids(task, "test")
    truth = list(map(parse, text(task, "test")))
    qs = questions(task, "test")
    requests = [(q.question, q.prefix) for q in qs]
    tables = dictionaries()
    for method in ("raw", "literal", "prior", "permuted"):
        z = target
        if method == "permuted":
            z = target[np.random.default_rng(8731).permutation(len(target))]
        arr = developer_control(z, target, ids, truth, decoder, qs, task, method)
        if method in ("literal", "prior"):
            del arr["error"]
        packed(SCORES / f"task-{task}-0-{method}.npz", **arr)
    for rate in rates:
        cap = cap_for(task, rate)
        name = f"task-{task}-test"
        for method in ("flow", *MODES, *SEMANTIC_RIVALS):
            path = SCORES / f"task-{task}-{cap}-{method}.npz"
            if path.exists():
                continue
            wire = wire_for(name, cap, method)
            spec = Payload(wire).spec
            public = tables[spec.rank] if method == "shared_vq" else None
            z, pred, inputs = isolated(
                wire,
                decoder=decoder,
                requests=requests,
                public=public,
                mode=method if method in MODES else "full",
            )
            assert z.shape == target.shape
            facts = decode(z, decoder)
            if pred != predict(facts, qs):
                raise ArithmeticError("Independent process answers disagree")
            arr = group_semantic(z, target, ids, facts, truth, qs, pred)
            if method == "flow":
                ref = high_accuracy(wire)
                ref_facts = decode(ref, decoder)
                ref_pred = predict(ref_facts, qs)
                info = compare(z, ref)
                info.update(
                    {
                        "panel": name,
                        "cap": cap,
                        "rows": len(z),
                        "changed_facts": sum(a != b for a, b in zip(facts, ref_facts, strict=True)),
                        "changed_answers": sum(
                            a.answer != b.answer for a, b in zip(pred, ref_pred, strict=True)
                        ),
                    }
                )
                save_json(SCORES / f"accuracy-task-{task}-{cap}.json", info)
                arr_ref = group_semantic(ref, target, ids, ref_facts, truth, qs, ref_pred)
                packed(SCORES / f"task-{task}-{cap}-reference.npz", **arr_ref)
                rng = np.random.default_rng(8731)
                shuffled = z[rng.permutation(len(z))]
                arr_shuf = developer_control(
                    shuffled, target, ids, truth, decoder, qs, task, "shuffle"
                )
                packed(SCORES / f"task-{task}-{cap}-flow_shuffled.npz", **arr_shuf)
            packed(path, **arr, inputs=json.dumps(inputs))
        print("restored", task, cap, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("semantic", "attention", "numerical"))
    p.add_argument("--tasks", nargs="*", type=int, choices=TASKS, default=TASKS)
    p.add_argument("--rates", nargs="*", type=int, choices=PERCENTS, default=PERCENTS)
    p.add_argument("--caps", nargs="*", type=int, choices=BOOK_CAPS, default=BOOK_CAPS)
    a = p.parse_args()
    if a.panel == "semantic":
        for task in a.tasks:
            semantic_panel(task, a.rates)
    else:
        for cap in a.caps:
            (attention_panel if a.panel == "attention" else numerical_attention)(cap)
