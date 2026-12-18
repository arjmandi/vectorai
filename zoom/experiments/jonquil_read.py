"""New evidence under two frozen readers. Do not load labels here."""

import hashlib
import sys
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.jonquil import HOME, PARTS, Inputs
from src.lavender import ADAPTERS, logits
from src.myrtle import batches
from src.myrtle_data import Panel
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def path(part, mode):
    check(part in PARTS and mode in ADAPTERS)
    return HOME / (part + "_" + mode + ".npz")


def name(part, mode):
    return "jonquil_" + part + "_" + mode


def target(part, mode):
    return f"JONQUIL-{part.upper()}-{mode.upper()}-LOGITS"


def raw_hash(t):
    return hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()


def read(part, mode, p):
    check_seals(target(part, mode))
    (r,) = table(name(part, mode))
    f = path(part, mode)
    check(digest(f) == r["sha"])
    with np.load(f) as z:
        a = z["extra"]
    out = p.attach(logits(mode, part), a)
    check(raw_hash(out) == r["full_hash"])
    return out


def sample(lengths):
    return np.argsort(lengths, kind="stable")[np.linspace(0, len(lengths) - 1, 128, dtype=int)]


def audit(old, source, new, results, run):
    base = np.full((len(source.length), 3), np.nan, dtype="f")
    base[source.lookup] = old
    check(np.array_equal(base[source.lookup], old) and np.isfinite(base).all())
    tested = np.zeros(len(base), bool)
    ids = sample(source.length)
    tested[ids] = True
    count = 0
    for ix in batches(source.length):
        if tested[ix].any():
            out = run(*source.inputs(ix))
            check(np.array_equal(out, base[ix]))
            count += len(ix)
    ix = sample(new.length)
    extra = np.concatenate([run(*new.inputs(j, unit=512)) for j in ix.reshape(-1, 8)])
    ref = results[ix]
    d = np.abs(ref - extra).max(1)
    margin = np.diff(np.sort(ref, axis=1)[:, 1:]).ravel()
    changes = ref.argmax(1) != extra.argmax(1)
    check(np.isfinite(d).all() and (margin[changes] <= 2 * d[changes] + 1e-5).all())
    return dict(
        repeated=len(ids),
        old_checked=count,
        pad_n=len(ix),
        pad_flips=int(changes.sum()),
        pad_error=float(d.max()),
        changed_margin=float(margin[changes].max(initial=0)),
    )


def execute(part, mode, action):
    import mlx.core as mx

    from src.myrtle_net import infer

    from .myrtle_train import load, seal

    check(part in PARTS and mode in ADAPTERS and action in ("export", "verify"))
    seal()
    check_seals(
        "JONQUIL-PLAN",
        "JONQUIL-READ-PLAN",
        "JONQUIL-CORE",
        "JONQUIL-INPUT-CODE",
        "JONQUIL-READ-CODE",
        "MYRTLE-READ-CODE",
        "LAVENDER-FIT-CORE",
    )
    if action == "verify":
        check_seals(target(part, mode))
    model, row = load(mode)
    p = Inputs.load(part)
    old = logits(mode, part)
    earlier = Panel.load(part)
    tick = clock()
    extra = infer(model, p.extra)
    elapsed = clock() - tick
    total = p.attach(old, extra)
    report = audit(
        old,
        earlier,
        p.extra,
        extra,
        lambda ids, mask: np.asarray(model(mx.array(ids), mx.array(mask))),
    )
    f = path(part, mode)
    check(action == "export" or f.exists())
    sha = save(f, dict(extra=extra))
    record = dict(
        part=part,
        mode=mode,
        epoch=row["epoch"],
        weights=row["sha"],
        n=len(total),
        old=p.base,
        new=len(extra),
        extra_tokens=len(p.extra.ids),
        raw=raw_hash(extra),
        full_hash=raw_hash(total),
        sha=sha,
        **report,
        seconds=elapsed,
        peak=mx.get_peak_memory(),
    )
    key = name(part, mode)
    if action == "export":
        write(key, [record])
    (seen,) = table(key)
    check(all(str(v) == seen[k] for k, v in record.items() if k not in ("seconds", "peak")))
    print(part, mode, action, len(extra), report, sha, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
