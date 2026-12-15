"""Learned lexical statistics and an optional lookup keyed by an exact article and role."""

import zlib
from dataclasses import dataclass

import numpy as np
import orjson

from .native import extension
from .two_roles import ROLES, source_key
from .twowiki import HOME


@dataclass
class Vocabulary:
    counts: np.ndarray
    entries: dict

    @staticmethod
    def empty():
        return Vocabulary(extension("two_vocabulary").empty(len(ROLES)), {})

    def update(self, title, sentences, role, indices):
        support = [int(j in indices) for j in range(len(sentences))]
        engine = extension("two_vocabulary")
        engine.add(self.counts, sentences, [role] * len(sentences), support)
        key = source_key(title, sentences)
        roles = self.entries.setdefault(key, {})
        for r in (role, -1):
            values = roles.setdefault(str(r), [0] * (len(sentences) + 1))
            for j in indices:
                if 0 <= j < len(sentences):
                    values[j + 1] += 1
            values[0] += 1

    def features(self, title, sentences, role):
        reads = self.entries.get(source_key(title, sentences), {})
        n = len(sentences)
        out = np.zeros((n, 16), "f")
        for a, code in enumerate([str(role), "-1"]):
            if code not in reads:
                continue
            row = reads[code]
            if len(row) != n + 1 or row[0] <= 0:
                raise ValueError("Check reference key")
            v = np.asarray(row[1:], "f")
            counts, top = row[0], v.max()
            out[:, a * 8 : a * 8 + 8] = np.column_stack(
                [
                    np.full(n, counts),
                    v,
                    v / counts,
                    top - v,
                    np.full(n, top / counts),
                    np.full(n, v.sum() / counts),
                    np.full(n, (v > 0).sum()),
                    np.full(n, len(reads) - 1),
                ]
            )
        return out

    def terms(self, lines, role):
        return extension("two_vocabulary").score(self.counts, lines, [role] * len(lines))

    def store(self, release):
        a = HOME / f"freq-{release}.npz"
        b = HOME / f"observed-{release}.zlib"
        np.savez_compressed(a, counts=self.counts)
        b.write_bytes(zlib.compress(orjson.dumps(self.entries), 6))
        return a.stat().st_size, b.stat().st_size

    @staticmethod
    def load(release, memory=True):
        a = HOME / f"freq-{release}.npz"
        b = HOME / f"observed-{release}.zlib"
        with np.load(a) as f:
            counts = f["counts"]
        entries = orjson.loads(zlib.decompress(b.read_bytes())) if memory else {}
        return Vocabulary(counts, entries)
