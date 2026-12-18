"""Write raw layer responses to a private, content-checked numerical store."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .petal import check
from .tulip import ROOT, digest, save
from .velocity_store import check_seals


def signature(names):
    check_seals(*names)
    h = sha256()
    for name in names:
        h.update((ROOT / (name + ".sha256")).read_bytes())
    return h.hexdigest()


def commit(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def record(f, evidence, meta, x):
    f = Path(f)
    note = f.with_suffix(".json")
    check(
        not note.exists()
        and x.ndim == 3
        and np.isfinite(x).all()
        and x.dtype == np.dtype("float32")
    )
    sha = save(f, dict(values=x))
    row = {**meta, "context": commit(evidence), "sha": sha, "bytes": f.stat().st_size}
    pending = note.with_suffix(".pending")
    pending.write_text(json.dumps(row, allow_nan=False) + "\n")
    pending.replace(note)
    return row


def response(f, row, shape):
    f = Path(f)
    check(int(row["bytes"]) == f.stat().st_size and digest(f) == row["sha"])
    with np.load(f) as z:
        check(z.files == ["values"])
        x = z["values"]
    check(x.shape == shape and np.isfinite(x).all() and x.dtype == np.dtype("float32"))
    return x


def previous(f, evidence, shape):
    f = Path(f)
    note = f.with_suffix(".json")
    if not note.exists():
        return None
    row = json.loads(note.read_bytes())
    check(row["context"] == commit(evidence), "Input or model changed before resuming")
    response(f, row, shape)
    return row
