"""Fixed additional query directions. No grading in this module."""

import hashlib
import json
import subprocess
import sys

import numpy as np
from common import BOOK, BOOKS, CACHE, OUTPUT, digest, save_array, save_json, verify
from novels import attend, calibration, original

SOURCES = {
    "alice": (66201, "b433948dacaf5b5b24a358883023a70bcb3ec27e3cb53fd1986a93bac1d5ade5"),
    "oz": (66202, "a59b49afc2a9f2e6f6f9aced5f10a04485201409d3861b8009ac2f0395020c4c"),
}
STRENGTHS = {"prose": 1.0, "amplified": 1.5}


def inputs():
    rows = []
    for name, (seed, key) in SOURCES.items():
        path = BOOK / f"{name}-q.npy"
        if not path.exists():
            code = """
import sys
import numpy as np
import torch
from src.encoder import Encoder, batch_text, read
torch.set_num_threads(5)
enc=Encoder()
records=batch_text(read(sys.argv[1]), enc.tok)
_,h=enc.features([r["text"] for r in records],True)
np.save("tmp/"+sys.argv[1]+"-q.npy",h["q"])
"""
            subprocess.run([sys.executable, "-c", code, name], cwd=BOOK.parent, check=True)
        a = np.load(verify(path, key), mmap_mode="r")
        chosen = np.random.default_rng(seed).permutation(len(a) // 32)[:64]
        rows.append(a[chosen[:, None] * 32 + np.arange(32)[None, :]])
    q = np.concatenate(rows).reshape(4096, 12, 32).astype(np.float64)
    return q, np.arange(0, 4097, 32), np.repeat([0, 1], 64)


def path_for(b, label):
    return CACHE / f"directions-{b}-{label}.npy"


def targets(b, label):
    info = json.loads((OUTPUT / f"directions-{b}.json").read_text())
    return np.load(verify(path_for(b, label), info[label]["sha256"]), mmap_mode="r")


def response():
    q, starts, strata = inputs()
    common = {row.tobytes() for s in ("train", "val") for row in calibration(s)}
    overlaps = sum(row.tobytes() in common for row in q)
    all_x = np.concatenate([q * v for v in STRENGTHS.values()])
    for b in BOOKS:
        info = {
            "rows": len(q),
            "blocks": len(strata),
            "calibration_matches": overlaps,
            "directions_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
        }
        if (OUTPUT / f"directions-{b}.json").exists() and all(
            path_for(b, label).exists() for label in STRENGTHS
        ):
            for label in STRENGTHS:
                targets(b, label)
            continue
        k, v = original(b)
        y = np.empty_like(all_x)
        for j in range(12):
            y[:, j] = attend(np.ascontiguousarray(all_x[:, j]), k[:, j], v[:, j])
            print(b, j + 1, flush=True)
        assert np.isfinite(y).all()
        for label, arr in zip(STRENGTHS, np.split(y, len(STRENGTHS)), strict=True):
            path = path_for(b, label)
            save_array(path, arr)
            info[label] = {"strength": STRENGTHS[label], "sha256": digest(path)}
        save_json(OUTPUT / f"directions-{b}.json", info)


if __name__ == "__main__":
    response()
