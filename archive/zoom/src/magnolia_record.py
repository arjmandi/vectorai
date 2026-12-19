"""Compress measured responses after evaluating the equation on each subword."""

import numpy as np

from .azalea import projection
from .guten import check
from .magnolia import quadrature

ORDER = 8
SCHEDULE = quadrature(ORDER)
PROJECT = projection(512, 32)
DIRECT = 128
END = 224
WIDTH = 368


def assemble(local, integral, hidden):
    check(
        local.shape == integral.shape
        and local.shape == hidden.shape[:2] + (48, 7)
        and hidden.shape[-1] == 512
    )

    def flat(x):
        return x.reshape(*x.shape[:2], -1)

    p = flat(local[..., :2])
    z = hidden @ PROJECT
    signed = local[..., 2] + local[..., 3]
    point = flat(np.stack((signed, local[..., 4]), axis=-1))
    value = flat(integral[..., 2:5])
    x = np.concatenate((p, z, point, value), axis=-1)
    check(
        x.shape[-1] == WIDTH
        and np.isfinite(x).all()
        and (p >= 0).all()
        and (point[..., 1::2] >= 0).all()
        and (value[..., 2::3] >= 0).all()
    )
    return x


def read_batch(net, work):
    from time import perf_counter as clock

    from .magnolia import batch

    t = clock()
    src, tgt = batch(work)
    d = net.open(src, tgt)
    start = clock()
    null, token, _ = net.plain(d, 0.0)
    full = net.read(d, 1.0)
    first = clock()
    a = np.zeros_like(full.signal)
    pad, err, norm = full.pad, full.err, full.norm
    for p, w in SCHEDULE:
        y = net.read(d, p)
        pad = max(pad, y.pad)
        err = max(err, y.err)
        norm = max(norm, y.norm)
        a += np.float32(w) * y.signal
    last = clock()
    check(pad == 0 and norm < 0.0001 and err < 0.001)
    data = assemble(full.signal, a, d.hidden.numpy())
    response = a[:, :, :, 2:4].sum((2, 3), dtype=float)
    store = []
    rows = []
    for j, c in enumerate(work):
        x = c.compact(data[j])
        b = x.astype("<f2")
        check(np.isfinite(b).all())
        k = len(c.question)
        diff = float(full.ll[j]) - float(null[j])
        value = response[j].sum()
        word = response[j, c.pos].sum()
        prompt = response[j, : c.pos[0]].sum()
        end = response[j, len(c.ids) - 1]
        stored = b[:, END:].reshape(len(b), 48, 3)[:, :, :2].astype(float).sum()
        check(abs(word + prompt + end - value) < 1.0e-7 and np.all(response[j, len(c.ids) :] == 0))
        check(
            abs(full.token[j, :k].mean() - full.ll[j]) < 0.0001
            and abs(token[j, :k].mean() - null[j]) < 0.0001
        )
        store.append((c.at, b, full.token[j, :k], token[j, :k]))
        rows.append(
            dict(
                index=int(c.at),
                n=k,
                words=len(b),
                change=diff,
                total=value,
                rows=word,
                prompt=prompt,
                end=end,
                residual=abs(value - diff),
                rounded=abs(stored - word),
                max_error=np.max(abs(x - b.astype("f"))),
            )
        )
    now = clock()
    bill = dict(
        encode=start - t,
        regular=first - start,
        integrate=last - first,
        store=now - last,
        prefill=src.size,
        target=tgt.size,
        err=err,
        blocked=pad,
        norm=norm,
    )
    return store, rows, bill


def schedule(jobs, limit=6):
    # Reorder only paid requests indexed by their original address.
    order = sorted(jobs, key=lambda c: (len(c.question) // 5, len(c.ids), c.at))
    for j in range(0, len(order), limit):
        yield order[j : j + limit]


def pack(jobs, keep, result):
    order = sorted(result, key=lambda r: r[0])
    check([r[0] for r in order] == list(range(len(jobs))) == [c.at for c in jobs])
    _, words, full, base = zip(*order, strict=True)
    lo = np.asarray([c.left for c in jobs])
    hi = np.asarray([c.right for c in jobs])
    lengths = np.array([len(c.question) for c in jobs])
    check(
        np.array_equal(hi - lo, list(map(len, words)))
        and np.array_equal(lengths, list(map(len, full)))
    )
    values = np.concatenate(words)
    logs = np.concatenate(full)
    null = np.concatenate(base)
    check(values.shape == ((hi - lo).sum(), WIDTH) and len(logs) == len(null) == lengths.sum())
    check(keep.size == len(jobs))
    for j in range(0, len(base), keep.shape[1]):
        values_null = np.stack(base[j : j + keep.shape[1]])
        check(np.ptp(values_null, axis=0).max() < 0.0001)
    return dict(
        keep=keep,
        lo=lo,
        hi=hi,
        ptr=np.r_[0, (hi - lo).cumsum()],
        offset=np.r_[0, lengths.cumsum()],
        words=values,
        full=logs,
        base=null,
    )
