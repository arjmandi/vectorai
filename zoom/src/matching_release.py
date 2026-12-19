"""Pin public MIT implementation for reproducible checks. No external code is vendored."""

import hashlib
from functools import lru_cache

from .data import CACHE

REF = "2020f6d37940fe013e7e7f1ebf409e5d107c5670"
REMOTE = f"https://raw.githubusercontent.com/adamzweiger/compaction/{REF}/"
WORK = CACHE / "matching"
BASE = WORK / "original"
PIN = {
    "LICENSE": "d977c492c04057bc835f722f529092b71bd12e3c547be19445b8ff1fb2df059b",
    "base.py": "0ad25ccb5d14c784e054604b370d418d9bffb946f884e51ffb10fc6353491990",
    "highest_attention_keys.py": "7444e73f3b03f35b09f015fd7000deedb27fe870e50bd629523b8eb32f043cf9",
    "omp.py": "109d3c387c1502000809394d03b94b10f7e740ba3639278481777507a076c60f",
}


def check(ok, *message):
    if not ok:
        raise ValueError(message or "Invalid comparison")


def verified(name, data):
    check(name in PIN and hashlib.sha256(data).hexdigest() == PIN[name], name)


def verify():
    for name in PIN:
        verified(name, (BASE / name).read_bytes())
    for directory in (CACHE, WORK, BASE):
        init = directory / "__init__.py"
        check(not init.exists() or init.read_bytes() == b"", init)


@lru_cache(maxsize=1)
def released():
    verify()
    from tmp.matching.original import base, highest_attention_keys, omp

    for module in (base, highest_attention_keys, omp):
        check(module.__file__ == str(BASE / (module.__name__.rsplit(".", 1)[-1] + ".py")))
    return highest_attention_keys.HighestAttentionKeysCompaction, omp.OMPCompaction
