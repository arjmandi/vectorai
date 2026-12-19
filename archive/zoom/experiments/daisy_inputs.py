"""Check question and display identities against the earlier model. Seal only unlabeled inputs."""

from time import perf_counter as clock

import numpy as np

from src.daisy import HOME, file, pack, rows, source, tokenizer
from src.lilac import SPLITS
from src.petal import check
from src.tulip import save
from src.velocity_store import check_seals

from .bluebell_views import inspect
from .common import write
from .lilac_inputs import requests
from .rooted_data import tab


def visit(t, part):
    start = clock()
    items = requests(part)
    plan = inspect(part, items)
    baseline = [r for r in tab("bluebell_views") if r["part"] == part]
    check(baseline == [{k: str(v) for k, v in r.items()} for r in plan])
    d = pack(t, items)
    n = len(d["ptr"]) - 1
    lengths = np.diff(d["ptr"])
    f = file(part, "input")
    sha = save(f, d)
    rec = dict(
        part=part,
        n=len(items),
        views=d["lookup"].size,
        prompts=n,
        logical_unique=lengths.sum(),
        logical_all=lengths[d["lookup"]].sum(),
        maximum=lengths.max(),
        seconds=clock() - start,
        bytes=f.stat().st_size,
        signature=plan[0]["signature"],
        sha=sha,
    )
    check(n == plan[0]["distinct"])
    check([r["words"] for r in plan] == d["words"].sum(0).tolist())
    y = source(part, rec)
    for start in range(0, n, 128):
        partseq = rows(y, start, min(n, start + 129))
        check(partseq == sorted(partseq))
    return rec


def main():
    check_seals(
        "DAISY-PLAN",
        "DAISY-INPUT-CODE",
        "BLUEBELL-VIEWS",
        "BLUEBELL-VIEWS-CODE",
        "PETAL-CORE",
        "TULIP-INPUT-CODE",
        "ORCHID-INPUT-CODE",
        "LILAC-INPUTS",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    t = tokenizer()
    summary = []
    for part in SPLITS:
        r = visit(t, part)
        summary.append(r)
        print(
            part, r["views"], r["prompts"], r["logical_unique"], round(r["seconds"], 2), flush=True
        )
    write("daisy_inputs", summary)


if __name__ == "__main__":
    main()
