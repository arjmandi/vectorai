"""Fresh, independent CPU runs of the external span reader. No reference labels."""

import hashlib
import resource
import sys
from time import perf_counter as clock

import torch

from src.data import RESULTS
from src.diagonal_quotes import LEVELS, Menu, direct, serialize
from src.edge_data import digest
from src.enumeration import records
from src.native import extension

from .common import write
from .diagonal_modes import DECISIONS, HeadCall, frozen
from .diagonal_pilot import pick
from .diagonal_reader import CONFIGS, load, prepare
from .diagonal_validate import ROLES, methods
from .enumeration_fetch import verify
from .enumeration_reference import tokenizer

N = 192
REPS = 3


def key(x):
    record = " ".join(x.question) + "\n" + " ".join(x.words)
    return hashlib.sha256(record.encode()).digest()


def pick_cases(data, rep):
    if rep not in range(REPS) or len(data) < N:
        raise ValueError("Invalid service request")
    ids = sorted(range(len(data)), key=lambda k: key(data[k]))[:N]
    shift = rep * (N // REPS)
    return ids[shift:] + ids[:shift]


def label(run, config, role, rep):
    if (
        run not in ("pilot", "valid")
        or config not in CONFIGS
        or role not in ROLES
        or rep not in range(REPS)
    ):
        raise ValueError("Unknown job")
    return f"diagonal_{run}_{config}_{role}_{rep}"


def order(rep):
    return ROLES[rep:] + ROLES[:rep]


def warmup():
    from .diagonal_reader import COPY, FILE

    extension("diagonal")
    if digest(FILE) != COPY:
        raise OSError("Unverified model file")
    print("ready", digest(DECISIONS), frozen(), flush=True)


def menu_time(context, r, fn, z, response, rev):
    def cached():
        t = clock()
        menu = Menu.from_scores(context, r, fn, z)
        built = clock()
        blob = [serialize(context, menu.get(delta)) for delta in LEVELS]
        return blob, built - t, clock() - built, len(menu.entries)

    def repeated():
        t = clock()
        blob = [direct(context, r, fn, z, delta) for delta in LEVELS]
        return blob, clock() - t

    if rev:
        a, t0, t1, count = cached()
        b, t2 = repeated()
    else:
        b, t2 = repeated()
        a, t0, t1, count = cached()
    if a != b or a[len(LEVELS) // 2] != response:
        raise ArithmeticError("Unstable serialization")
    return dict(
        candidates=count,
        menu_build=t0,
        menu_zoom=t1,
        rescore=t2,
        zoom_bytes=sum(map(len, a)),
        zoom_sha256=hashlib.sha256(b"\n".join(a)).hexdigest(),
    )


@torch.inference_mode()
def serve(run, config, role, rep):
    torch.set_num_threads(1)
    job = label(run, config, role, rep)
    verify("MultiSpanQA_expand_data.zip")
    pilot = run == "pilot"
    if pilot:
        chosen = {config: dict(direct="thin_window", factor="thin_factor")}
        data = [r.x for r in records("train", labeled=False) if not r.x.held][:128]
        ids = [k for k, _ in pick("pilot", None)]
    else:
        chosen = frozen()
        data = [r.x for r in records("valid", labeled=False)]
        ids = pick_cases(data, rep)
    method = methods(config, chosen)[role]
    # A parent integrity check and native build precede all services.
    started = clock()
    tok = tokenizer()
    m = load(config, check=pilot)
    stage = HeadCall(m, config, method)
    ready = clock()
    rows = []
    for position, k in enumerate(ids):
        x = data[k]
        t0 = clock()
        context = " ".join(x.words)
        r = prepare(tok, x)
        size = r.length if stage.pad else r.n
        t1 = clock()
        cls, ctx = r.encoder(m)
        t2 = clock()
        z = stage(cls, ctx, size)
        t3 = clock()
        response = direct(context, r, stage, z, 0.0)
        t4 = clock()
        aux = menu_time(context, r, stage, z, response, (position + rep) % 2)
        meta = dict(config=config, role=role, method=method, rep=rep)
        rows.append(
            dict(
                **meta,
                position=position,
                case=k,
                words=len(x.words),
                tokens=r.length,
                clipped=int(r.clipped),
                width=r.n,
                setup=ready - started,
                tokenize=t1 - t0,
                encoder=t2 - t1,
                head=t3 - t2,
                decode=t4 - t3,
                total=t4 - t0,
                length=len(response),
                sha256=hashlib.sha256(response).hexdigest(),
                **aux,
            )
        )
        del z, cls, ctx
        if (position + 1) % 16 == 0:
            print(job, position + 1, round(clock() - started, 3), flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    for item in rows:
        item["rss"] = rss
    write(job, rows)
    print(
        job,
        len(rows),
        ready - started,
        sum(r["total"] for r in rows),
        rss,
        digest(RESULTS / (job + ".csv")),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        warmup()
    else:
        serve(*sys.argv[1:4], int(sys.argv[4]))
