"""One-time NPY shape migration for arrays written by the historical encoder."""

from hashlib import sha256

import numpy as np

from src.argument_data import D, load, read, save, vectors
from src.edge_data import digest
from src.vertex_study import verify


def payload(path):
    h = sha256()
    with path.open("rb") as file:
        file.seek(128)
        for block in iter(lambda: file.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def migrate():
    verify("ARGUMENT-HISTORY.sha256")
    rows = read("encoding")
    report = []
    for r in rows:
        path = vectors(r["side"])
        if digest(path) != r["sha256"]:
            raise ValueError("Check file identity")
        n = int(r["positions"])
        if path.stat().st_size != 128 + 4 * n * D:
            raise ValueError("Unexpected payload size")
        before = payload(path)
        temp = path.with_suffix(".canonical.npy")
        if temp.exists():
            raise ValueError("Existing staging path")
        with path.open("rb") as f, temp.open("xb") as target:
            original = f.read(128)
            if (f"'shape': (np.int64({n}), {D}), ").encode() not in original:
                raise ValueError("Expected historical header")
            np.lib.format.write_array_header_1_0(
                target, dict(descr="<f4", fortran_order=False, shape=(n, D))
            )
            if target.tell() != 128:
                raise ValueError("Changed offset")
            for block in iter(lambda: f.read(1 << 20), b""):
                target.write(block)
        values = np.load(temp, allow_pickle=False, mmap_mode="r")
        after = payload(temp)
        if values.shape != (n, D) or values.dtype != np.float32 or before != after:
            raise ValueError("Payload changed")
        del values
        # The old array can be reconstructed from this header and the unchanged payload.
        report.append(dict(side=r["side"], header=original.hex(), before=before, after=after))
        r["sha256"] = digest(temp)
    for r in rows:
        path = vectors(r["side"])
        path.with_suffix(".canonical.npy").replace(path)
    save("encoding", rows)
    save("migration", report)
    for r in rows:
        load(r["side"])


if __name__ == "__main__":
    migrate()
