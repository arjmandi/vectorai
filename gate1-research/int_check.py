"""Verify proposed invariant regions from each 896 B payload. No source or target choices."""

import base64
import hashlib
import json
import resource
import zlib
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from int_interval import S
from int_tube import Tube, row_total
from margin_report import shared
from relation_law import Flow
from surface_fit import CACHE, ROOT

from common import digest, save_json, verify

PROPOSAL = ROOT / "int-witness.json"


def binding(f, news):
    """Fingerprint exact binary coefficients underlying the real-valued differential equation."""
    m = hashlib.sha256()

    def tensor(x):
        a = x.detach().cpu().contiguous().numpy()
        m.update(str((a.shape, a.dtype.str)).encode("ascii"))
        m.update(a.tobytes(order="C"))

    for x in (f.g, f.rows, f.like, news[f.g], f.directions):
        tensor(x)
    for k, v in sorted(f.net.state_dict().items()):
        m.update(k.encode("ascii"))
        tensor(v)
    return m.hexdigest()


def verify_region(tube, limits):
    lower = tube.initial
    if limits.shape != lower.shape or limits.dtype != np.int64:
        raise ValueError("Invalid trial region")
    if np.any(lower > limits) or np.any(limits < 0) or np.any(row_total(limits) >= S // 2):
        raise ValueError("Initial state or majority condition failed")
    upper = tube.target(limits)
    if np.any(upper > limits):
        raise ValueError("No invariant region")
    return dict(
        max_initial=int(row_total(lower).max()),
        max_forcing=int(row_total(upper).max()),
        max_region=int(row_total(limits).max()),
        minimum_gap=int(S - 2 * row_total(limits).max()),
        constraints=int((limits > 0).sum()),
        at_limit=int(((limits > 0) & (upper == limits)).sum()),
    )


def check(row, p, public):
    begin = clock()
    i, side = row["i"], row["side"]
    path = CACHE / "counter-probe" / f"{i:02}-896-{side}.bin"
    blob = verify(path, row["digest"]).read_bytes()
    if len(blob) != 896:
        raise ValueError("Bad price")
    pkt = read(blob, p)
    if pkt["method"] != "field" or pkt.get("soft", False) or pkt["alpha"] != 4.0:
        raise ValueError("Wrong method or lift")
    f = Flow(pkt, p, public, dtype=torch.float64)
    if (
        len(f.local) != row["n"]
        or f.weight != 0.7
        or f.net.training
        or f.directions[~f.valid].any()
    ):
        raise ValueError("Not the specified equation")
    buf = zlib.decompress(base64.b64decode(row["caps"], validate=True))
    region = Tube(f, public[2], components=row["individual"])
    caps = np.frombuffer(buf, dtype="<u4").reshape(region.initial.shape).astype("i8")
    info = verify_region(region, caps)
    return dict(
        i=i,
        side=side,
        n=row["n"],
        individual=row["individual"],
        packet=row["digest"],
        coefficients=binding(f, public[2]),
        elapsed_s=clock() - begin,
        **info,
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    spec = json.loads(PROPOSAL.read_text())
    if (spec["version"], spec["S"], spec["cap"]) != (1, S, 896):
        raise ValueError("Mismatched proof")
    expected = [(i, side) for i in range(7) for side in ("after", "before")]
    if sorted((r["i"], r["side"]) for r in spec["rows"]) != expected:
        raise ValueError("Missing or repeated record")
    bank = shared()
    rows = []
    for r in spec["rows"]:
        row = check(r, *bank)
        rows.append(row)
        print(row["i"], row["side"], row["n"], row["minimum_gap"], flush=True)
    total = sum(r["n"] for r in rows)
    gap = min(r["minimum_gap"] for r in rows)
    result = dict(
        records=len(rows),
        positions=total,
        S=S,
        minimum_gap=gap,
        proposal=digest(PROPOSAL),
        elapsed_s=clock() - start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        checks={n: digest(ROOT / n) for n in ("int_interval.py", "int_tube.py", "int_check.py")},
        rows=rows,
    )
    save_json(ROOT / "int-proof.json", result)
    print(total, gap, S, flush=True)


if __name__ == "__main__":
    main()
