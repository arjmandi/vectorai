"""Run independent grouped questions on their prepared article, without labels."""

import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.elm import Branch, marks, reached
from src.elm_reader import mixed, service
from src.elm_store import PHASES, audit, cohort, load, methods, paths, save, save_table, sequence
from src.folio_build import timed
from src.folio_data import digest, pack
from src.folio_run import device
from src.vantage_data import require
from src.vantage_reader import prepare
from src.vantage_vote import GROUP
from src.velocity_store import check_seals

from .vantage_trial import election


def prepare_variant(net, ids, d, chunk=512):
    """Same prompt construction for all four independent depths."""
    if d in (28, 36):
        return prepare(net, ids, d, chunk)
    from mlx_lm.models.cache import make_prompt_cache

    from src.folio_mask import causal
    from src.folio_reader import freeze, tokens

    require(d in (20, 24) and len(net.layers) == 36 and chunk > 0 and ids)
    cache = make_prompt_cache(net)[:d]
    for i in range(0, len(ids), chunk):
        part = ids[i : i + chunk]
        h = net.model.embed_tokens(tokens(part))
        mask = causal(i, len(part))
        for layer, c in zip(net.layers[:d], cache, strict=True):
            h = layer(h, mask, c)
        mx.eval([c.state for c in cache])
    return freeze(cache, len(ids))


def common(archives):
    all_layers = archives[max(archives)]
    work = 0
    checks = []
    for d, entry in archives.items():
        require(len(entry) == d)
        if d == len(all_layers):
            continue
        for a, b in zip(entry, all_layers[:d], strict=True):
            require(a.length == a.offset == b.length == b.offset)
            for x, y in zip(a.arrays(), b.arrays(), strict=True):
                require(x.dtype == y.dtype and x.shape == y.shape)
                work += x.size
                checks.append(mx.array_equal(x, y))
    if checks:
        require(bool(mx.all(mx.stack(checks)).item()), "Independent caches differ")
    return work


def altered(t):
    pos = marks(t)
    copy = list(t)
    for a, b in zip(pos[:5], pos[1:6], strict=True):
        for i in range(a + 2, b):
            copy[i] = 71 if t[i] != 71 else 72
    require(marks(copy) == pos and t != copy)
    return copy


def check_siblings(net, archives, tails, voter, names, previous):
    width = min(len(tails), GROUP)
    require(width > 1)
    for k in names:
        z, p, s = previous[k]
        for parity in (0, 1):
            replacement = [
                t if i % 2 == parity else altered(t) for i, t in enumerate(tails[:width])
            ]
            a, b, c = service(net, archives[reached(k)], replacement, voter, k)
            require(np.array_equal(z[parity::2], a[parity::2]), "Sibling answer changed")
            if p is not None:
                require(b[parity::2] == p[parity::2], "Sibling mask changed")
            if s is not None:
                require(np.array_equal(c[parity::2], s[parity::2]), "Sibling signal changed")
    return list(names)


def output(spec, payload, elapsed):
    a, b, slot, k = spec
    answer, pos, _ = payload
    return dict(
        start=a, end=b, slot=slot, method=k, answer=answer.tolist(), positions=pos, seconds=elapsed
    )


def run(phase, article, net, voter, names):
    mx.clear_cache()
    mx.reset_peak_memory()
    ids = article.prefix()
    # Writer order uses public method names only, independent of question count.
    depths, _ = sequence(phase, article.number, 1, names)
    build = []
    archives = {}
    for d in depths:
        banks, fee = timed(prepare_variant, net, ids, d)
        archives[d] = banks
        build.append(dict(layers=d, seconds=fee, bytes=sum(b.size for b in banks)))
        print(article.name, "writer", d, round(fee, 3), flush=True)
    same, verify = timed(common, archives)
    header = digest(pack(build))
    print(article.name, "seal", header, same, flush=True)
    tails = article.tails()
    n = len(tails)
    writers, work = sequence(phase, article.number, n, names)
    require(writers == depths)
    calls = []
    first = {}
    start = clock()
    if phase == "transfer":
        for task in work:
            i, j, slot, k = task
            result, elapsed = timed(service, net, archives[reached(k)], tails[i:j], voter, k)
            if i == 0:
                first[k] = result
            calls.append(output(task, result, elapsed))
            if slot == 0:
                print(article.name, i, j, k, round(elapsed, 4), flush=True)
    else:
        rules = [Branch.parse(x) for x in names[1:]]
        for i in range(0, n, GROUP):
            for name, result in mixed(net, archives[28], tails[i : i + GROUP], voter, rules):
                q = work[len(calls)]
                require(q[0] == i and q[-1] == name)
                calls.append(output(q, result, None))
                if len(calls) % 40 == 0:
                    print(article.name, i, len(calls), name, round(clock() - start, 3), flush=True)
    duration = clock() - start
    peak = mx.get_peak_memory()
    siblings, extra = [], 0.0
    if phase == "transfer":
        siblings, extra = timed(check_siblings, net, archives, tails, voter, names, first)
    return dict(
        phase=phase,
        article=article.name,
        document=digest(pack(ids)),
        questions=digest(pack(tails)),
        build=build,
        header=header,
        common=same,
        verify=verify,
        peak=peak,
        work=duration,
        calls=calls,
        siblings=siblings,
        extra=extra,
    )


def main(phase, command):
    require(phase in PHASES and command in ("run", "verify"))
    proof = [
        "ELM-PLAN",
        "ELM-CORE",
        "ELM-DRIVER",
        "VANTAGE-INPUTS",
        "VANTAGE-READER",
        "FOLIO-READ-CODE",
        "VELOCITY-TRAIN-CODE",
        "COUNCIL-LAW",
        "COUNCIL-CHOICE",
    ]
    if phase != "pilot":
        proof += ["ELM-PILOT"]
    if phase in ("confirm", "transfer"):
        proof += ["ELM-SCREEN-CHOICES"]
    if phase == "transfer":
        proof += ["ELM-CONFIRM-CHOICES"]
    if command == "verify":
        proof += ["ELM-" + phase.upper()]
    check_seals(*proof)
    names = methods(phase)
    start = clock()
    voter = election()
    fee = clock() - start
    net = None
    launch = 0.0
    rows = []
    for article in cohort(phase):
        if not paths(phase, article)[1].exists():
            require(command == "run", "Missing delivery")
            if net is None:
                net, launch = device()
            x = run(phase, article, net, voter, names)
            x.update(launch=launch, readout=fee)
            audit(phase, article, names, x)
            save(phase, article, x)
            fee = launch = 0.0
        x, stamp = load(phase, article)
        _, info = audit(phase, article, names, x)
        rows.append(
            dict(
                **stamp,
                **info,
                wall=x["work"],
                extra=x["extra"],
                peak=x["peak"],
                writer=sum(w["seconds"] for w in x["build"]),
                verify=x["verify"],
                launch=x["launch"],
                readout=x["readout"],
            )
        )
        print("verified", phase, article.name, info, round(x["work"], 3), flush=True)
    save_table(phase + "_receipts", rows, command == "verify")


if __name__ == "__main__":
    main(*sys.argv[1:])
