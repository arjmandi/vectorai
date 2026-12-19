"""Build the two-window inference and shuffled-source jobs without labels."""

import sys
import time
from array import array

import numpy as np
from tokenizers import Tokenizer

from src.premise import Extract

from .common import write
from .evidence_profile import FILES, data, key, output
from .nli_setup import HOME


def make(split, shuffled):
    reader = Extract(Tokenizer.from_file(str(HOME / "tokenizer.json")))
    name = split + ("_wrong" if shuffled else "")
    items = []
    tokens = array("i")
    summary = []
    ptr = [0]
    meta = []
    for group in FILES:
        if not group.startswith(split + "_"):
            continue
        with np.load(output(group, shuffled)) as p:
            order = p["pairing"].tolist()
            draft = p["draft"].tolist()
        related = {key(s): s for _, _, s, _ in data(group)} if shuffled else {}
        before = len(ptr)
        start = time.perf_counter()
        count = len(tokens)
        for index, _lang, source, text in data(group):
            if shuffled:
                source = related[order[index]]
            assert key(text) == draft[index] and key(source) == order[index]
            marker = len(ptr) - 1
            for pairs, tags in reader.pairs(source, text):
                tokens.frombytes(pairs.tobytes())
                ptr.append(len(tokens))
                meta.append(tags)
            items.append(marker)
            if index % 250 == 0:
                print(
                    name,
                    group,
                    index,
                    len(ptr) - before,
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
        summary.append(
            dict(
                group=group[:-5],
                n=len(order),
                pairs=len(ptr) - before,
                tokens=len(tokens) - count,
                seconds=time.perf_counter() - start,
            )
        )
        print(summary[-1], flush=True)
    loc = HOME / (name + "-inputs.npz")
    items.append(len(ptr) - 1)
    assert tokens.itemsize == 4 and all(np.diff(items) > 0)
    np.savez(
        loc,
        items=np.asarray(items),
        ptr=np.asarray(ptr),
        meta=np.asarray(meta),
        token=np.frombuffer(tokens, dtype="i"),
    )
    write("nli_" + name + "_inputs", summary)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        make(job.split("_")[0], job.endswith("_wrong"))
