"""Independent scene splits for the writer experiment. Questions stay at the grader."""

import hashlib
import json
import tarfile
from dataclasses import dataclass

import numpy as np
from common import BABI_HASH, CACHE, OUTPUT, TASKS, digest, save_array, save_csv, verify
from hidden import PROJECTION, raw_states
from stories import NAMES, Question, nbytes

HOME = CACHE / "machine"
MANIFEST = OUTPUT / "machine-inputs.csv"
HALVES = ("dev", "test")
GROUPS = ("composition", "roles", "negation", "mixed")
ORDER = (2, 5, 9)
assert set(TASKS) == set(ORDER)


@dataclass(frozen=True)
class Scene:
    task: int
    sentences: tuple
    questions: tuple


@dataclass(frozen=True)
class Collection:
    split: str
    i: int
    group: str
    scenes: tuple

    @property
    def key(self):
        return f"{self.split}-{self.i:03d}"

    def sentences(self):
        return [s for item in self.scenes for s in item.sentences]

    def questions(self):
        qs = []
        offset = 0
        for k, scene in enumerate(self.scenes):
            for q in scene.questions:
                qs.append(
                    Question(
                        q.question,
                        q.prefix + offset,
                        q.answer,
                        tuple(i + offset for i in q.support),
                        k,
                    )
                )
            offset += len(scene.sentences)
        return qs


def scenes(tf, task, lang="en", split="train"):
    file = f"tasks_1-20_v1-2/{lang}/qa{task}_{NAMES[task]}_{split}.txt"
    sentences, qs, lookup = [], [], {}
    with tf.extractfile(file) as data:
        for raw in data:
            sid, content = raw.decode().strip().split(" ", 1)
            if sid == "1" and sentences:
                yield Scene(task, tuple(sentences), tuple(qs))
                sentences, qs, lookup = [], [], {}
            if "\t" in content:
                question, answer, source = content.split("\t")
                ids = tuple(lookup[int(i)] for i in source.split())
                qs.append(Question(question.strip(), len(sentences), answer.strip(), ids, 0))
            else:
                lookup[int(sid)] = len(sentences)
                sentences.append(content)
    if sentences:
        yield Scene(task, tuple(sentences), tuple(qs))


def independent():
    material = {}
    used = set()
    with tarfile.open(verify(CACHE / "babi.tar.gz", BABI_HASH)) as tf:
        for t in ORDER:
            known = {item.sentences for sp in ("train", "test") for item in scenes(tf, t, "en", sp)}
            unique = []
            for item in scenes(tf, t, "en-10k"):
                if item.sentences not in known and item.sentences not in used:
                    used.add(item.sentences)
                    unique.append(item)
            assert len(unique) == 1800 and all(len(item.questions) == 5 for item in unique)
            order = np.random.default_rng(812703 + t).permutation(len(unique))
            material[t] = [unique[i] for i in order]
    result = {}
    for half, split in enumerate(HALVES):
        docs, mixed = [], []

        def add(group, items, docs=docs, split=split):
            for j in range(0, len(items), 20):
                docs.append(Collection(split, len(docs), group, tuple(items[j : j + 20])))

        for t, group in zip(ORDER, GROUPS[:3], strict=True):
            seq = material[t][900 * half : 900 * (half + 1)]
            add(group, seq[:600])
            mixed.extend(seq[600:])
        np.random.default_rng(85371 + half).shuffle(mixed)
        add("mixed", mixed)
        assert len(docs) == 135
        result[split] = docs
    return result


def path(key):
    return HOME / "inputs" / (key + ".npy")


def make():
    info = json.loads((OUTPUT / "shared.json").read_text())
    with np.load(verify(PROJECTION, info[PROJECTION.name]["sha256"])) as frame:
        center, basis = frame["center"], frame["basis"]
    rows = []
    for split, docs in independent().items():
        lines = [s for doc in docs for s in doc.sentences()]
        # Compute every distinct hidden state deterministically, without an embedding
        # table in the public models. Expand only into the writer's temporary input.
        distinct, indices = np.unique(lines, return_inverse=True)
        unique = (raw_states(distinct.tolist()) - center) @ basis
        y = unique[indices]
        pos = 0
        for doc in docs:
            sentences = doc.sentences()
            n = len(sentences)
            h = y[pos : pos + n]
            assert h.shape == (n, 24)
            pos += n
            dst = path(doc.key)
            save_array(dst, h)
            size = nbytes(sentences)
            rows.append(
                {
                    "split": split,
                    "key": doc.key,
                    "group": doc.group,
                    "sentences": n,
                    "questions": len(doc.questions()),
                    "bytes": size,
                    "cap": (size * 2 + 99) // 100,
                    "source_sha256": hashlib.sha256(
                        ("\n".join(sentences) + "\n").encode()
                    ).hexdigest(),
                    "sha256": digest(dst),
                }
            )
        assert pos == len(lines)
        print(split, len(docs), len(lines), len(distinct), flush=True)
    save_csv(MANIFEST, rows)


if __name__ == "__main__":
    make()
