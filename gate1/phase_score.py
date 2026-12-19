"""Grade every structured collection, edit and rewording after independent restoration."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import spectral as law
from common import OUTPUT, save_csv, save_json, verify
from interpreter import answer
from machine import assets, attributes, observations, words
from phase_data import EXTENTS, HOME, REPEATS, frames, path
from phase_fit import OTHERS, SPECTRAL, caps, cases, location, methods
from phase_isolate import worker

TABLE = OUTPUT / "phase-outcomes.csv"
CHANGES = OUTPUT / "phase-transitions.csv"
AUDIT = OUTPUT / "phase-audit.csv"


@dataclass
class Answers:
    values: np.ndarray
    correct: np.ndarray
    verified: np.ndarray


def observe(read, t):
    facts = attributes.typed(read["fields"])
    predictions = [answer(facts, q.question, q.prefix) for q in t.questions]
    accurate = np.asarray(
        [a.answer == q.answer for a, q in zip(predictions, t.questions, strict=True)]
    )
    same = np.array([a == b for a, b in zip(facts, t.facts, strict=True)])
    denial = read["fields"][:, 0] == 1
    verified = (
        np.array(
            [
                set(a.evidence) == set(q.support) and all(same[i] for i in a.evidence)
                for a, q in zip(predictions, t.questions, strict=True)
            ]
        )
        & accurate
    )
    slots = read["slots"]
    result = dict(
        facts=int(same.sum()),
        clauses=int((slots == t.slots).all(axis=1).sum()),
        words=int((t.slots != 0).sum()),
        occupied=int(((slots != 0) | (t.slots != 0)).sum()),
        matches=int(((slots == t.slots) & (slots > 0)).sum()),
        denials=int(t.denial.sum()),
        kept=int((t.denial & denial).sum()),
        added=int((~t.denial & denial).sum()),
        answers=int(accurate.sum()),
        strict=int(verified.sum()),
    )
    for i, group in enumerate(("roles", "negation", "composition")):
        result[group] = int(verified.reshape(-1, 3, 2)[:, i].sum())
    return result, Answers(np.array([a.answer for a in predictions]), accurate, verified)


def oracle(y, head, word):
    fields, _ = attributes.infer(y, head)
    return dict(z=y, fields=fields, slots=words.predict(y, word), solve_s=0, read_s=0)


def verify_de(data, read, target, head, word):
    z = read["z"]
    ref = law.solve(data, reference=True)[0]
    alt = law.solve(data, disable=True)[0]
    result = {}
    for name, val in (("reference", ref), ("removed", alt)):
        fields, _ = attributes.infer(val, head)
        result[name + "_relative"] = float(np.linalg.norm(val - z) / np.linalg.norm(z))
        result[name + "_fact_changes"] = int(np.sum((fields != read["fields"]).any(axis=1)))
        result[name + "_clause_changes"] = int(
            np.sum((words.predict(val, word) != read["slots"]).any(axis=1))
        )
        result[name + "_error_sq"] = float(np.sum((target - val) ** 2))
    return result


def compare(first, second, which):
    values = dict(
        count=int(which.sum()),
        changed=int((first.values[which] != second.values[which]).sum()),
        both=int((first.correct[which] & second.correct[which]).sum()),
        both_verified=int((first.verified[which] & second.verified[which]).sum()),
    )
    return values


def grade(fixture, entry, clients, head, word, cache):
    key = fixture.key
    truth = observations.prepare(fixture, word)
    y = np.load(verify(path(key), entry["sha256"]))
    base = dict(
        index=fixture.index,
        key=key,
        order=fixture.order,
        scenes=fixture.n,
        positions=len(y),
        questions=len(truth.questions),
        utf8=int(entry["bytes"]),
        energy=float(np.sum(y * y)),
    )
    info = json.loads((HOME / "logs" / (key + ".json")).read_text())
    assert [(r["cap"], r["method"]) for r in info] == [
        (c, m) for c in caps(len(y)) for m in methods(c)
    ]
    rows, changes, checks = [], [], []
    for item in [dict(cap=0, used=0, method="raw"), *info]:
        method = item["method"]
        cap = item["cap"]
        if method == "raw":
            result = oracle(y, head, word)
        else:
            data = verify(location(key, cap, method), item["sha256"]).read_bytes()
            if len(data) != cap or any(data[item["used"] :]):
                raise ValueError("Invalid byte accounting")
            reader = clients["spectral" if method in SPECTRAL else method]
            result = reader.request(data)
            if (
                fixture.index == 0
                and fixture.n == EXTENTS[-1]
                and cap == 2048
                and method == "zoom_ode"
            ):
                checks.append(dict(input=key, **verify_de(data, result, y, head, word)))
        assert result["z"].shape == y.shape
        metrics, pred = observe(result, truth)
        err = float(np.sum((y - result["z"]) ** 2))
        rows.append(
            dict(
                **base,
                cap=cap,
                method=method,
                used=item["used"],
                inspect_s=item.get("inspection_s", 0),
                write_s=item.get("seconds", 0),
                solve_s=float(result["solve_s"]),
                read_s=float(result["read_s"]),
                modes=item.get("modes", 0),
                captured_sq=item.get("captured_sq", 0),
                prequant_sq=item.get("prequant_sq", ""),
                rounding_l2=item.get("rounding_l2", ""),
                projected_miss=item.get("projected_miss", ""),
                sha256=item.get("sha256", ""),
                error_sq=err,
                **metrics,
            )
        )
        if fixture.n == EXTENTS[-1]:
            if fixture.order == "structured":
                cache[method, cap] = pred
            if fixture.order in ("exceptions", "reworded"):
                edits = np.repeat(fixture.edits, 6)
                first = cache[method, cap]
                for label, idx in (
                    (("edited", edits), ("unaffected", ~edits))
                    if fixture.order == "exceptions"
                    else (("paraphrase", ~edits),)
                ):
                    changes.append(
                        dict(
                            index=fixture.index,
                            method=method,
                            cap=cap,
                            subset=label,
                            **compare(first, pred, idx),
                        )
                    )
    return rows, changes, checks


def run(numbers, report):
    with np.load(assets.word_head()) as bag:
        word = dict(bag)
    head = np.load(assets.head())
    entries = {t["key"]: t for t in cases()}
    with ExitStack() as stack:
        clients = {k: stack.enter_context(worker(k)) for k in ("spectral", *OTHERS)}
        for i in numbers:
            output = HOME / "scores" / f"{i:02d}.json"
            if output.exists():
                continue
            cache = {}
            tables = [[], [], []]
            for f in frames(i):
                pieces = grade(f, entries[f.key], clients, head, word, cache)
                for table, piece in zip(tables, pieces, strict=True):
                    table.extend(piece)
            save_json(output, tables)
            print("graded", i, len(tables[0]), flush=True)
    if report:
        tables = [[], [], []]
        for i in range(REPEATS):
            result = json.loads((HOME / "scores" / f"{i:02d}.json").read_text())
            for table, rows in zip(tables, result, strict=True):
                table.extend(rows)
        for out, rows in zip((TABLE, CHANGES, AUDIT), tables, strict=True):
            save_csv(out, rows)
        print("observations", list(map(len, tables)))


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--numbers", nargs="*", type=int, choices=range(REPEATS), default=range(REPEATS))
    q.add_argument("--report", action="store_true")
    args = q.parse_args()
    run(args.numbers, args.report)
