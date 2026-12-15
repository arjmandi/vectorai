"""Complete the tiny-draft cache for *every* short task, including ones with no tiny label."""

import argparse
import json

from .lexsum_generate import LOCAL, run


def prepare(part):
    def read(level):
        return json.loads((LOCAL / f"prompt_{level}_{part}.json").read_bytes())

    short = read("short")
    have = {r["index"]: r["text"] for r in read("tiny")}
    assert {r["index"]: r["text"] for r in short if r["index"] in have} == have
    rows = [r for r in short if r["index"] not in have]
    label = "rest_" + part
    (LOCAL / f"prompt_tiny_{label}.json").write_text(json.dumps(rows, ensure_ascii=False))
    print(label, len(rows), flush=True)
    return label


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--stage", action="store_true")
    a = p.parse_args()
    task = prepare(a.part)
    if not a.stage:
        run("tiny", task, None, a.threads)
