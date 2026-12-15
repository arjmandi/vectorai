"""Training-only parity and implementation pilots. Never read a validation label."""

import sys
from time import perf_counter as clock

import torch

from src.diagonal import Head, Strip
from src.enumeration import records
from src.native import extension

from .common import write
from .diagonal_reader import CONFIGS, decode, dense, load, materialize, prepare
from .enumeration_reference import tokenizer

FAST = ("factor", "tile", "shear", "gather")


def compare(reference, reply, band):
    i, d = band.addresses
    j = i + d
    data = {}
    for key, x, y in zip(("start", "end", "final"), reference[:3], reply[:3], strict=True):
        a = x[i, j]
        b = y[i, j]
        diff = (a - b).abs()
        if not diff.isfinite().all():
            raise ArithmeticError("Non-finite legal output")
        data[key] = diff.max().item()
    if not torch.equal(reference[-1], reply[-1]):
        raise ArithmeticError("Different numerical threshold")
    a = decode(*reference[2:], band.n)
    b = decode(*reply[2:], band.n)
    data.update(
        quotes=len(a), changed=int(a != b), different=len(set(map(tuple, a)) ^ set(map(tuple, b)))
    )
    return data


def pick(group, tok):
    # Finite groups served by training-only indices, with no reference text or labels.
    xs = [ex.x for ex in records("train", labeled=False) if not ex.x.held][:128]
    if group == "pilot":
        candidates = sorted(range(len(xs)), key=lambda k: (len(xs[k].words), k))
        for k in candidates[:4]:
            yield k, xs[k]
    elif group == "profile":
        candidates = sorted(range(len(xs)), key=lambda k: (prepare(tok, xs[k]).n, k))
        for j in (0, 5, 15, 26, 38, 51, 64, 77, 89, 102, 115, 127):
            k = candidates[j]
            yield k, xs[k]
    else:
        raise ValueError("Only training pilots here")


@torch.inference_mode()
def pilot(group):
    torch.set_num_threads(1)
    extension("diagonal")
    tok = tokenizer()
    cases = list(pick(group, tok))
    rows = []
    for key, (gap, pad) in CONFIGS.items():
        m = load(key)
        fast = {name: Head(m, gap, name) for name in FAST}
        for seq, (k, req) in enumerate(cases):
            r = prepare(tok, req)
            r.check(tok, req)
            size = r.length if pad else r.n
            st = Strip(r.n, size, gap)
            t = clock()
            cls, ctx = r.encoder(m)
            z = clock()
            ref = dense(m, cls, ctx, size)
            rd = clock() - z
            spans = decode(*ref[2:], r.n)
            materialize(req, r, spans)
            if ref[-1].item() < -5000:
                raise ArithmeticError("Invalid cutoff")
            if pad and spans != r.original(m):
                raise ArithmeticError("Released example disagrees")
            begin = len(rows)
            names = FAST[seq % 4 :] + FAST[: seq % 4]
            for name in names:
                t0 = clock()
                out = fast[name](cls, ctx, size)
                trial = clock() - t0
                measure = compare(ref, out, st)
                rows.append(
                    dict(
                        config=key,
                        case=k,
                        n=st.n,
                        size=st.size,
                        gap=st.gap,
                        kept=len(st.addresses[0]),
                        dense=st.size**2,
                        clipped=int(r.clipped),
                        encoder_s=z - t,
                        dense_s=rd,
                        method=name,
                        method_s=trial,
                        threshold=ref[-1].item(),
                        **measure,
                    )
                )
                del out
            write("diagonal_" + group, rows)
            block = rows[begin:]
            print(
                key,
                k,
                st.n,
                *(round(next(r["method_s"] for r in block if r["method"] == q), 4) for q in FAST),
                max(t["final"] for t in block),
                sum(t["changed"] for t in block),
                flush=True,
            )
            del ctx, cls, ref
        del m, fast


if __name__ == "__main__":
    pilot(sys.argv[1])
