"""Verify the frozen public test files against both released source revisions."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "tmp" / "conda_splits"
SOURCE = "bd4857f1f2819937f1505925ad8c809544e8e5ef"
STUDY = "628f4b319524192c557c3295dee15b07907c85d5"
BINDINGS = [
    [
        "data/condaqa_test.json",
        13839047,
        "fd7a59ba20ac0720aaff29acebb8b9c06d6490ee",
        "ffd7f4ad85689b2317283430a226cd759c3ccc40070e6a32652e7ae84ae90e8e",
    ],
    [
        "data/few-shot/test_splits/conda_fewshot_test_1.json",
        3890457,
        "4204e315d99d0cda51a1031960aa9c37f898935d",
        "4e0f62616298ad2bc82d2aa709a05f6ec71d4bb7b8d306f85ef51a722eed691a",
    ],
    [
        "data/few-shot/test_splits/conda_fewshot_test_2.json",
        4077318,
        "0be48f3471898b75302b868f70dc4d9b4ca76b5c",
        "32e7187cd7f7e9114fee0793f929543a09513ef7274d5876f0706cc72ade4084",
    ],
    [
        "data/few-shot/test_splits/conda_fewshot_test_3.json",
        4011756,
        "3aa3a76c25a82811866b0695129926f77d12cdc2",
        "921d9fad23bedb64500b15b0f40c5b4c96d9f9a546bf7619386dd982c9c48e4c",
    ],
    [
        "data/few-shot/test_splits/conda_fewshot_test_4.json",
        4103568,
        "0e2092bc9a0c4b9c6553adc6900155128c041678",
        "7ff1ef831aaec4c77fba7b091537968319007157dcd7e01af2001c8ffc7b6124",
    ],
    [
        "data/few-shot/test_splits/conda_fewshot_test_5.json",
        3747294,
        "7d727bd8377950e08efc19f5dc6b8ea34e9acaf8",
        "a14de12bdd447d8c1d6eaffd6bd7be86931fc5259d6ed95da05893ef617737cf",
    ],
]


def verify(f, index):
    _, size, git, content = BINDINGS[index]
    data = f.read_bytes()
    prefix = f"blob {len(data)}\0".encode()
    if (
        len(data) != size
        or hashlib.sha256(data).hexdigest() != content
        or hashlib.sha1(prefix + data, usedforsecurity=False).hexdigest() != git
    ):
        raise ValueError(f"{f} differs from one of the two public releases")
    return data


def file(index):
    if index == 0:
        return ROOT / "tmp" / "lilac" / "data" / "test.json"
    return HOME / ("test_" + str(index) + ".json")


def load(index):
    data = verify(file(index), index)
    return [json.loads(k) for k in data.splitlines()]


def run(mode):
    if mode not in ("fetch", "verify"):
        raise ValueError(mode)
    HOME.mkdir(exist_ok=True)
    for j, item in enumerate(BINDINGS):
        f = file(j)
        if mode == "fetch" and not f.exists() and j:
            url = (
                f"https://raw.githubusercontent.com/AbhilashaRavichander/CondaQA/{SOURCE}/{item[0]}"
            )
            p = f.with_suffix(".partial")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--proto",
                    "=https",
                    "--max-time",
                    "180",
                    "--retry",
                    "3",
                    "-o",
                    str(p),
                    url,
                ],
                check=True,
            )
            verify(p, j)
            p.replace(f)
        rows = load(j)
        print(j, len(rows), list(rows[0]), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
