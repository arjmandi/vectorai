"""Recreate Beam Retrieval from the original question and raw sentences, retaining local IDs."""

import csv
import sys
import time

import numpy as np
from sentencepiece import SentencePieceProcessor

from src.data import CACHE, RESULTS, key

from .common import write


def raw(split):
    import pyarrow.parquet as pq

    files = (
        [CACHE / "hotpot.parquet"]
        if split == "test"
        else [CACHE / f"hotpot_train{i}.parquet" for i in [0, 1]]
    )
    with (RESULTS / f"hot_{split}_ids.csv").open() as f:
        ids = [t["id"] for t in csv.DictReader(f)]
    wanted = set(ids)
    assert len(wanted) == len(ids)
    index = 0
    for part in files:
        for batch in pq.ParquetFile(part).iter_batches(
            batch_size=512, columns=["id", "question", "context"]
        ):
            select = [j for j, x in enumerate(batch.column("id").to_pylist()) if x in wanted]
            if not select:
                continue
            for item in batch.take(select).to_pylist():
                assert item["id"] == ids[index]
                index += 1
                context = item["context"]
                titles = context["title"]
                rank = sorted(range(len(titles)), key=lambda i: key(titles[i]))
                yield (
                    item["question"].removesuffix("?"),
                    [titles[i] + "".join(context["sentences"][i]) for i in rank],
                )
    assert index == len(ids)


def prepare(split):
    folder = CACHE / "beam"
    start = time.perf_counter()
    d = list(raw(split))
    t = SentencePieceProcessor(model_file=str(folder / "spm.model"))
    assert [t.id_to_piece(i) for i in range(3)] == ["[PAD]", "[CLS]", "[SEP]"]
    n = np.array([len(c) for _, c in d], int)
    assert (n <= 10).all() and (n >= 2).all()
    q = t.encode([q for q, _ in d], num_threads=3)
    docs = t.encode([s for _, a in d for s in a], num_threads=3)
    rows = []
    bodies = []
    m = 0
    for i, words in enumerate(q):
        assert len(words) < 510
        row = [words]
        for j in range(n[i]):
            passage = docs[m]
            m += 1
            row.append(passage[: 512 - len(words)])
            cap = (510 - len(words)) // 2
            rows.append(
                dict(
                    row=i,
                    document=j,
                    query=len(words),
                    tokens=len(passage),
                    first=1 + min(len(words) + len(passage), 510 - cap),
                    truncated=int(len(words) + len(passage) > 510 - cap),
                )
            )
        bodies.extend(row)
    assert m == len(docs)
    offsets = np.cumsum([0] + [len(v) for v in bodies])
    ids = np.fromiter((k for seq in bodies for k in seq), dtype="i4", count=int(offsets[-1]))
    np.savez(folder / f"{split}.npz", ids=ids, ptr=offsets, n=n)
    elapsed = time.perf_counter() - start
    write(
        "beam_inputs_" + split,
        [
            dict(
                split=split,
                examples=len(d),
                docs=len(docs),
                tokens=ids.size,
                mean_q=np.mean(list(map(len, q))),
                mean_passage=np.mean(list(map(len, docs))),
                mean_first=np.mean([a["first"] for a in rows]),
                truncated_first=np.mean([a["truncated"] for a in rows]),
                setup_s=elapsed,
                bytes=(folder / f"{split}.npz").stat().st_size,
            )
        ],
    )
    print(split, len(d), len(docs), ids.size, elapsed, flush=True)


class Pool:
    def __init__(self, split):
        with np.load(CACHE / f"beam/{split}.npz") as f:
            self.data = f["ids"]
            self.ptr = f["ptr"]
            self.n = f["n"]
        self.first = np.r_[0, np.cumsum(self.n + 1)]
        assert self.first[-1] == len(self.ptr) - 1

    def text(self, i, j=-1):
        a, b = self.ptr[self.first[i] + j + 1 : self.first[i] + j + 3]
        return self.data[a:b]

    def sequence(self, i, j, t=-1):
        # The authors append a final separator but give it attention-mask value zero.
        # Removing the masked site keeps the visible sequence positions unchanged.
        q = self.text(i)
        cap = 510 - (510 - len(q)) // 2
        head = np.concatenate((np.array([1], "i4"), q, self.text(i, j)))[: cap + 1]
        if t < 0:
            return head
        if t == j:
            raise ValueError("Beam cannot repeat a title")
        return np.concatenate((head, self.text(i, t)))[:511]


if __name__ == "__main__":
    for job in sys.argv[1:]:
        prepare(job)
