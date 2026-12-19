"""Fit a fully charged, unequal-rate static control only from projected states."""

import struct
import zlib

import numpy as np
from budget import cap_for
from common import digest, save_json
from fit import log_path, record_path
from hidden import READER, trajectory_path
from interpreter import decode
from partition import cost, radix
from partition_fit import table
from partition_local import HEADER, MAGIC, size
from record import half, pack, quantize
from static import assign


def optimize(z, reader, cap):
    n, d = z.shape
    facts = decode(z, reader)
    names = sorted({f for f in facts if f.verb == "give"})
    mask = np.array([f.verb == "give" for f in facts])
    sent = pack(mask.astype(int), 1)
    k = len(names)
    tr = np.stack([z[[f == item for f in facts]].mean(0) for item in names])
    for b1 in (4, 8, 16):
        data, states = quantize(tr, b1) if b1 != 16 else (half(tr), tr.astype("<f2").astype(float))
        if decode(states, reader) == names:
            break
    else:
        raise ArithmeticError("Transfer centroid cannot be decoded")
    codes = radix([names.index(f) for f in facts if f.verb == "give"], k)
    available = cap - HEADER.size - len(sent) - len(data) - len(codes)
    other = z[~mask]
    options = []
    tables = {}
    for b2 in (4, 8, 16):
        for k2 in range(2, 65):
            if cost(len(other), k2) + size(k2, d, b2) > available:
                break
            if k2 not in tables:
                tables[k2] = table(other, k2).astype(float)
            cent = tables[k2]
            payload, rounded = quantize(cent, b2) if b2 != 16 else (half(cent), cent)
            ids = assign(other, rounded)
            loss = float(np.sum((other - rounded[ids]) ** 2))
            options.append((loss, b2, k2, payload, radix(ids, k2)))
    if not options:
        raise ValueError("No secondary payload fits")
    _, b2, k2, payload, extra = min(options, key=lambda o: o[0])
    body = sent + data + payload + codes + extra
    fields = (MAGIC, b1, b2, d, n, k, k2, 5, len(body))
    prefix = HEADER.pack(*fields, 0)[:-4]
    checksum = zlib.crc32(body, zlib.crc32(prefix))
    wire = prefix + struct.pack("<I", checksum) + body
    if len(wire) > cap:
        raise ValueError("Excess bytes")
    parts = {
        "transfers": int(mask.sum()),
        "header": len(prefix) + 4,
        "mask": len(sent),
        "transfer_table": len(data),
        "other_table": len(payload),
        "transfer_codes": len(codes),
        "other_codes": len(extra),
        "padding": cap - len(wire),
        "transfer_centers": k,
        "other_centers": k2,
        "transfer_precision": b1,
        "other_precision": b2,
    }
    return wire.ljust(cap, b"\0"), parts


def fit():
    cap = cap_for(5, 2)
    z = np.load(trajectory_path(5, "test"))
    wire, detail = optimize(z, np.load(READER), cap)
    path = record_path("task-5-test", cap, "priority_local")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wire)
    save_json(
        log_path("task-5-test", cap, "priority_local"),
        {
            "panel": "task-5-test",
            "method": "priority_local",
            "cap": cap,
            "used": cap - detail["padding"],
            "tables": [],
            "sha256": digest(path),
            "table_bytes": 0,
            "components": detail,
        },
    )
    print(detail)


if __name__ == "__main__":
    fit()
