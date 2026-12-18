"""Literal request-local reuse of identical displays for paired comparisons only."""

from dataclasses import dataclass

import numpy as np

from .catnip_display import NAMES, Material
from .data import CACHE
from .guten import check
from .lilac import SPLITS
from .myrtle_data import Panel
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "jonquil"
PARTS = ("dev", "test")
IDS = (0, 34, 14, 106)
DISPLAYS = ("earlier", "group", "ordinary", "simple")


def menu():
    check_seals("CATNIP-DEV-GRADED")
    selectors = table("catnip_choice")
    check(tuple(int(t["index"]) for t in selectors) == IDS[1:])
    check(tuple(t["name"] for t in selectors) == tuple(NAMES[i] for i in IDS[1:]))
    return np.asarray(IDS)


def path(part):
    check(part in PARTS)
    return HOME / (part + "_inputs.npz")


def encode(tokenizer, rows, codes, old):
    n = len(rows)
    check(codes.shape == (n, len(IDS), 4) and old.lookup.shape == (n, 4))
    check((codes[:, :, 0] == 0).all() and (codes[:, :, 3] == codes[:, :1, 3]).all())
    base = len(old.length)
    lookup = np.full(codes.shape, -1, dtype="i")
    words = np.zeros_like(lookup)
    used = np.zeros_like(lookup)
    ptr = [0]
    tokens = []
    for i, (q, plans) in enumerate(zip(rows, codes, strict=True)):
        source = Material.from_item(q)
        seen = {}
        for j, plan in enumerate(plans):
            check(np.all((plan[:-1] & plan[1:]) == plan[:-1]))
            for k, t in enumerate(source.show(plan)):
                display = t.rendered()
                if display not in seen:
                    ids = tokenizer.encode(display, q.question).ids
                    check(
                        3 <= len(ids) <= 512 and ids[0] == 1 and ids[-1] == 2 and ids.count(2) >= 2
                    )
                    if j == 0:
                        key = old.lookup[i, k]
                        a, b = old.ptr[key : key + 2]
                        check(np.array_equal(old.ids[a:b], ids))
                    else:
                        key = base + len(ptr) - 1
                        tokens.extend(ids)
                        ptr.append(len(tokens))
                    seen[display] = key, len(ids)
                key, length = seen[display]
                if j == 0:
                    check(key == old.lookup[i, k])
                lookup[i, j, k] = key
                words[i, j, k] = t.count
                used[i, j, k] = length
    current = np.diff(ptr)
    lengths = np.r_[old.length, current]
    check(np.array_equal(lengths[lookup], used))
    check(np.array_equal(np.unique(lookup), np.arange(len(lengths))))
    check((words <= np.array([0, 48, 112, 224])).all() and (np.diff(words, axis=2) >= 0).all())
    check(np.all(lookup[:, :, (0, 3)] == lookup[:, :1, (0, 3)]))
    return dict(
        ids=np.array(tokens, "i"),
        ptr=np.array(ptr, "i8"),
        lookup=lookup,
        words=words,
        used=used,
        base=np.array(base, "i8"),
    )


@dataclass
class Inputs:
    extra: Panel
    lookup: np.ndarray
    words: np.ndarray
    used: np.ndarray
    base: int

    @classmethod
    def load(cls, part):
        check_seals("JONQUIL-" + part.upper() + "-INPUTS")
        (r,) = table("jonquil_" + part + "_inputs")
        check(digest(path(part)) == r["sha"])
        with np.load(path(part)) as z:
            p = Panel(z["ids"], z["ptr"], np.arange(len(z["ptr"]) - 1, dtype="i"))
            a = cls(p, z["lookup"], z["words"], z["used"], int(z["base"]))
        check(a.lookup.shape == a.used.shape == a.words.shape == (SPLITS[part][0], len(IDS), 4))
        check(int(r["new"]) == len(p.lookup) and int(r["old"]) == a.base)
        check(np.array_equal(np.unique(a.lookup), np.arange(a.base + len(p.lookup))))
        return a

    def attach(self, earlier, extra):
        check(
            earlier.shape == (len(self.lookup), 4, 3) and extra.shape == (len(self.extra.lookup), 3)
        )
        old = self.lookup[:, 0]
        seen = np.full((self.base, 3), np.nan, dtype=earlier.dtype)
        seen[old] = earlier
        check(np.isfinite(seen).all() and np.array_equal(seen[old], earlier))
        out = np.vstack((seen, extra))[self.lookup]
        check(np.isfinite(out).all() and np.array_equal(out[:, 0], earlier))
        check(np.all(out[:, :, (0, 3), :] == out[:, :1, (0, 3), :]))
        return out
