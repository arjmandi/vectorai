"""Extract source/candidate signals for LongNovel independently of any judge output."""

import hashlib
import itertools
import sys
import time

import numpy as np
import orjson

from src.corroborate import profile, shape

from .longnovel_data import FILES, HOME, sha


def records(name):
    """Stream objects in the release's pretty-printed JSON arrays."""
    assert sha(HOME / name) == FILES[name]
    with (HOME / name).open("rb") as file:
        assert next(file).strip() == b"["
        current = []
        for line in file:
            if not current and line.strip() == b"]":
                return
            current.append(line)
            if line.strip() in (b"},", b"}"):
                yield orjson.loads(b"".join(current).strip().rstrip(b","))
                current = []
        raise ValueError("Incomplete array")


def data(name):
    for i, x in enumerate(records(name)):
        lang = x["language"].strip("_")
        assert lang in ("zh", "en")
        yield i, lang, x["article"], x["summary"]


def key(x):
    return hashlib.sha256(x.encode()).hexdigest()


def output(name, shuffled):
    return HOME / (name[:-5] + ("-permuted" if shuffled else "-direct") + ".npz")


def build(name, shuffled=False):
    items = []
    t = time.perf_counter()
    if shuffled:
        rows = list(data(name))
        swaps = {}
        for lang in ("en", "zh"):
            members = [i for i, code, _, _ in rows if code == lang]
            rng = np.random.default_rng(50155)
            for _ in range(500):
                v = rng.permutation(members)
                if all(rows[k][2] != rows[m][2] for k, m in zip(members, v, strict=True)):
                    swaps.update(zip(members, v, strict=True))
                    break
            else:
                raise ArithmeticError("No shuffled pairing")
    for j, lang, source, summary in rows if shuffled else data(name):
        a = rows[swaps[j]][2] if shuffled else source
        desc = profile(a, summary, lang)
        items.append(
            dict(
                case=j,
                lang=lang,
                edition=key(source),
                draft=key(summary),
                pairing=key(a),
                style=shape(summary, lang),
                source=shape(a, lang),
                **desc,
            )
        )
        if j % 250 == 0:
            print(name, shuffled, j, round(time.perf_counter() - t, 2), flush=True)
    pack = {k: np.asarray([x[k] for x in items]) for k in items[0]}
    for k in ("style", "source", "local", "flow", "scan", "mass"):
        assert np.isfinite(pack[k]).all()
        pack[k] = pack[k].astype("f")
    loc = output(name, shuffled)
    np.savez(loc, **pack)
    print(loc.name, len(items), round(time.perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    for split, name in itertools.product(sys.argv[1:], FILES):
        parts = split.split("-")
        if name.startswith(parts[0] + "_"):
            build(name, len(parts) > 1)
