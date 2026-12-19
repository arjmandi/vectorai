"""Validated private calls. Never write prompts, quotations or decoded text to result files."""

import csv
import json
from dataclasses import dataclass
from fractions import Fraction

from src.data import RESULTS, key
from src.finish_contract import INTACT, validate
from src.turns import formatted

from .common import tokens
from .finish_generate import queue
from .turn_generate import BASE, load_work
from .turn_score import unknown


@dataclass(frozen=True)
class Reply:
    question: int
    step: int
    text: str
    prompt: str
    tokens: int
    generated: int
    seconds: float

    @property
    def abstain(self):
        return unknown(self.text)

    @property
    def bag(self):
        return () if self.abstain else tuple(tokens(self.text))


def records(name):
    with (RESULTS / f"{name}.csv").open(newline="") as f:
        yield from csv.DictReader(f)


def private(task):
    requests, digest = load_work(task)
    outcome = json.loads((BASE / f"{task}-outputs.json").read_bytes())
    if outcome["digest"] != digest or outcome["setup"] < 0:
        raise ValueError("Request binding")
    for a, b in zip(requests, outcome["records"], strict=True):
        validate(a, b)
        yield a["item"], list(zip(a["turns"], b["results"], strict=True))


def response(panel):
    if panel == "given":
        files = ["cube-test"]
        expected = {
            (int(v["item"]), int(v["mask"])): v["prompt"] for v in records("cube_test_inputs")
        }
        n, size = 464, 16
    elif panel == "found":
        files = queue("test", "base")
        expected = {
            (int(v["item"]), INTACT.index(v["role"])): v["fingerprint"]
            for v in records("finish_test_inputs")
            if v["role"] in INTACT
        }
        n, size = 1366, 3
    else:
        raise ValueError("Unknown corpus")
    for task in files:
        for i, pairs in private(task):
            sample = {}
            for prompt, obs in pairs:
                role = obs["role"]
                if panel == "found" and role not in INTACT:
                    continue
                j = int(role) if panel == "given" else INTACT.index(role)
                s = prompt["users"][0]
                if key(formatted(s)) != expected.pop((i, j)):
                    raise ValueError("Prompt has been changed")
                sample[j] = Reply(
                    i, j, obs["text"], s, obs["tokens"], obs["generated"], obs["seconds"]
                )
            if sorted(sample) != list(range(size)):
                raise ValueError("An expansion is missing")
            yield i, sample
            n -= 1
    if n or expected:
        raise ValueError("Missing or repeated question")


def reference(panel):
    if panel == "given":
        for v in records("cube_test_responses"):
            yield (
                (int(v["item"]), int(v["mask"])),
                (v["digest"], Fraction(int(v["numerator"]), int(v["denominator"]))),
            )
    elif panel == "found":
        for v in records("finish_test_base_answers"):
            if v["role"] not in INTACT:
                continue
            # Single scores, denominators bounded by the two actual word counts.
            value = Fraction(v["f1"]).limit_denominator(1_000_000)
            if abs(float(value) - float(v["f1"])) > 2e-15:
                raise ArithmeticError("Unrecoverable rational grade")
            yield (int(v["item"]), INTACT.index(v["role"])), (v["answer"], value)
    else:
        raise ValueError("Unknown corpus")


def verify(panel, item, sample, reference):
    result = {}
    for j, q in sample.items():
        expected, value = reference[item, j]
        text = q.text.strip() if panel == "found" else q.text
        if key(text) != expected or not (0 <= value <= 1) or (q.abstain and value):
            raise ValueError("An answer does not match the previously scored response")
        result[j] = value
    return result
