"""NumPy-only question reader for the independent example kit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import owner_code
import reserve_wire
import window_head
import window_model
import window_wire

import factor_code
import innovation
import phase_static
from interpreter import answer
from machine import attributes, words


def npz(file):
    with np.load(file, allow_pickle=False) as arrays:
        return dict(arrays)


def restore(packet, shared):
    w = Path(packet).read_bytes()
    if len(w) != 2048:
        raise ValueError("This kit expects 2,048-byte records")
    if w[:4] in (window_wire.MAGIC, reserve_wire.MAGIC):
        frame = npz(shared / "frame.npz")
        p = npz(shared / "prior.npz")
        p.update(center=frame["center"], basis=frame["basis"])
        if w[:4] == reserve_wire.MAGIC:
            p.update(npz(shared / "reserve.npz"))
            method = reserve_wire.parse_wire(w)[0]
            solve = reserve_wire.solve
        else:
            method = window_wire.parse_wire(w)[0]
            solve = window_model.solve
        net = None if method == "mean" else npz(shared / f"net-{method}.npz")
        z = solve(w, p, net)
        f, t = window_head.infer(z, frame)
        bank = frame
    else:
        if w[:4] == innovation.MAGIC:
            z = innovation.solve(w)[0]
        elif w[:4] == phase_static.MAGIC:
            z = phase_static.solve(w, npz(shared / "period.npz"))
        elif w[:4] == factor_code.MAGIC:
            z = factor_code.solve(w)
        elif w[:4] == owner_code.MAGIC:
            z = owner_code.solve(w, npz(shared / "chain-prior.npz"))
        else:
            raise ValueError("Unknown format")
        bank = npz(shared / "words.npz")
        f = attributes.infer(z, np.load(shared / "reader.npy", allow_pickle=False))[0]
        t = words.predict(z, bank)
    if not np.isfinite(z).all():
        raise ValueError("Invalid solution")
    return attributes.typed(f), words.decode(t, bank), list(z.shape), hashlib.sha256(w).hexdigest()


def ask(packet, shared, prefix, query, row=None):
    f, t, shape, sha = restore(packet, shared)
    if prefix is None:
        prefix = len(f)
    if not query.split() or len(query.split()) < 3:
        raise ValueError("Use a supported question form")
    r = answer(f, query, prefix)
    indices = sorted(set(r.evidence) | ({row} if row is not None else set()))
    if not all(0 <= i < len(f) for i in indices):
        raise ValueError("Position outside the record")
    return dict(
        bytes=Path(packet).stat().st_size,
        shape=shape,
        packet_sha=sha,
        prefix=prefix,
        question=query,
        answer=r.answer or None,
        evidence=list(r.evidence),
        decoded=[dict(row=i, fact=f[i]._asdict(), predicted_text=t[i]) for i in indices],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("question")
    parser.add_argument("--prefix", type=int, help="Count of statements available to the question")
    parser.add_argument("--row", type=int, help="Also inspect this zero-based position")
    parser.add_argument("--shared", type=Path, default=Path(__file__).resolve().parent / "public")
    args = parser.parse_args()
    print(json.dumps(ask(args.packet, args.shared, args.prefix, args.question, args.row), indent=2))


if __name__ == "__main__":
    main()
