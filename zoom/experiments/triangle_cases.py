"""Reconstruct every historical request at its true retained prompt length, without grading."""

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.triangle import tally, trace

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
TURNS = CACHE / "turns"
OUT = ROOT / "results"
EARLY = ("qa", "accounts", "summary", "ladder")


def write(k, rows):
    with (OUT / f"triangle_{k}.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def read(path):
    return json.loads(path.read_bytes())


@dataclass(frozen=True)
class Chain:
    study: str
    task: str
    row: int
    slot: int
    role: str
    texts: tuple
    limits: tuple
    answers: tuple
    sizes: tuple

    def __post_init__(self):
        if not len(self.sizes) == len(self.answers) == len(self.limits) == len(self.texts) > 0:
            raise ValueError("Check sequence of requests")
        if any(
            m < 1 or a["generated"] > m or a["generated"] < 1
            for m, a in zip(self.limits, self.answers, strict=True)
        ):
            raise ValueError("Check output lengths")

    @property
    def events(self):
        return list(trace(self.sizes))

    @property
    def name(self):
        return f"{self.task}-{self.row}-{self.slot}"


def early(task):
    sources = read(CACHE / f"gen_{task}_inputs.json")
    records = read(CACHE / f"gen_{task}_outputs.json")
    if task == "accounts":
        ids = read(CACHE / "accounts" / "cohort.json")
        sources = [dict(row, item=i, kind=task) for row, i in zip(sources, ids, strict=True)]
    for i, (x, y) in enumerate(zip(sources, records, strict=True)):
        if (x["item"], x["kind"]) != (y["item"], y["kind"]):
            raise ValueError("Lost case")
        prompts = tuple(x["prefix"] + u for u in x["requests"])
        sizes = tuple(
            (a["total_tokens"], 0 if not j else y["shared"]) for j, a in enumerate(y["answers"])
        )
        if any(n - k != a["input"] for (n, k), a in zip(sizes, y["answers"], strict=True)):
            raise ValueError("Saved prefix length differs")
        yield Chain(
            task, task, i, 0, "original", prompts, tuple(x["limits"]), tuple(y["answers"]), sizes
        )
        if y["cold"] is not None:
            c = y["cold"]
            if c["input"] != sizes[-1][0]:
                raise ValueError("Different cold prompt")
            yield Chain(
                task,
                task,
                i,
                1,
                "cold",
                (prompts[-1],),
                (x["limits"][-1],),
                (c,),
                ((c["input"], 0),),
            )


def group(task):
    if task.startswith("book"):
        return "book-pilot" if "pilot" in task else "book"
    if task.startswith("test") or task.startswith("pilot"):
        return "turn-pilot" if "pilot" in task else "turn"
    if task.startswith(("finish", "cube")):
        return "-".join(task.split("-")[:2])
    raise ValueError("Unknown study")


def waves(task):
    src = (TURNS / (task + "-inputs.json")).read_bytes()
    answers = read(TURNS / (task + "-outputs.json"))
    if answers["digest"] != hashlib.sha256(src).hexdigest():
        raise ValueError("Changed inputs")
    for i, (x, y) in enumerate(zip(json.loads(src), answers["records"], strict=True)):
        if x["item"] != y["item"]:
            raise ValueError("Mismatched item")
        count = 0
        for j, r in enumerate(x["turns"]):
            a = tuple(u for u in y["results"] if u["slot"] == j)
            n = len(a)
            if any(
                u["role"] != r["role"]
                or u["level"] != ii
                or [u["tokens"], u["kept"]] != s
                or u["prefill"] != s[0] - s[1]
                or u["offset"] - u["dropped"] != u["kept"]
                for ii, (s, u) in enumerate(zip(r["lengths"], a, strict=True))
            ):
                raise ValueError("Inconsistent prefix")
            yield Chain(
                group(task),
                task,
                i,
                j,
                r["role"],
                tuple(r["users"]),
                (80,) * n,
                a,
                tuple(map(tuple, r["lengths"])),
            )
            count += len(a)
        if count != len(y["results"]):
            raise ValueError("Orphan observation")


def all_cases():
    for k in EARLY:
        yield from early(k)
    for path in sorted(TURNS.glob("*-outputs.json")):
        yield from waves(path.name.removesuffix("-outputs.json"))


def audit():
    groups = defaultdict(list)
    any_case = defaultdict(list)
    chosen = set()
    all_ids = set()
    for c in all_cases():
        if c.name in all_ids:
            raise ValueError("Repeated chain")
        all_ids.add(c.name)
        for i, v in enumerate(c.events):
            groups[c.study, c.role, i].append(v)
            any_case[c.study].append(v)
            if v.affected:
                chosen.add(c.name)
    rows = [dict(study=k[0], role=k[1], step=k[2], **tally(v)) for k, v in sorted(groups.items())]
    totals = [dict(study=k, **tally(v)) for k, v in sorted(any_case.items())]
    print("Chains", len(all_ids), "potentially affected", len(chosen))
    for k, v in sorted(any_case.items()):
        s = tally(v)
        print(
            k,
            *(
                s[a]
                for a in ("calls", "warm", "local", "inherited", "both", "affected", "full_prompt")
            ),
        )
    write("counts", totals)
    write("groups", rows)


if __name__ == "__main__":
    audit()
