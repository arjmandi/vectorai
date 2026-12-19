"""Verified public model loader. No development or test data."""

import json
from functools import lru_cache

import numpy as np
from common import CACHE, OUTPUT, verify

ROOT = CACHE / "machine" / "public"


def head():
    info = json.loads((OUTPUT / "shared.json").read_text())
    return verify(CACHE / "reader.npy", info["reader.npy"]["sha256"])


def word_head():
    info = json.loads((OUTPUT / "machine-words.json").read_text())
    return verify(ROOT / "words.npz", info["sha256"])


def path(code, part):
    info = json.loads((OUTPUT / f"machine-fit-{code}.json").read_text())[part]
    return verify(ROOT / f"{code}-{part}.npz", info["sha256"])


@lru_cache(maxsize=128)
def parameters(code, part):
    with np.load(path(code, part), allow_pickle=False) as data:
        return dict(data)
