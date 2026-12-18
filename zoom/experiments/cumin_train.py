"""Run one fixed positive-span training pass and compare exactly restored endpoints."""

import sys
from time import perf_counter as clock

import numpy as np

from src.caraway_reader import WordReader, network
from src.cumin import HOME
from src.cumin_train import (
    SEED,
    WEIGHTS,
    arrays,
    batches,
    enroll,
    evaluate,
    peak,
    read_rows,
    restore,
    step,
)
from src.guten import check
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def run(action):
    import torch
    from safetensors.torch import save_file

    check(action in ("pilot", "fit", "verify"))
    check_seals(
        "CUMIN-INPUT-CODE",
        "CUMIN-INPUTS",
        "CUMIN-TRAIN-CODE",
        "CUMIN-TRAIN-PLAN",
        "CARAWAY-READ-CODE",
    )
    if action == "verify":
        check_seals("CUMIN-TRAINED")
    start = clock()
    WordReader()
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    net = network()
    d = arrays()
    length = np.diff(d["ptr"])
    fit = batches(np.flatnonzero(d["desc"][:, 5] == 0), length, True)
    checkset = batches(np.flatnonzero(d["desc"][:, 5] == 1), length, False)
    print("batches", len(fit), len(checkset), int(length.sum()), torch.__version__, flush=True)
    if action == "pilot":
        checkset = checkset[:2]
    targets = {0, len(fit) // 4, len(fit) // 2, len(fit)}
    results = {}
    rows = []

    def record(i):
        y = evaluate(net, d, checkset)
        results["step" + str(i)] = y
        m = y[:, 3:].mean(0)
        rows.append(dict(step=i, n=len(y), exact=m[0], overlap=m[1], left=m[2], right=m[3]))
        print("checked", i, len(y), *np.round(m * 100, 3), round(clock() - start, 3), flush=True)

    record(0)
    if action == "verify":
        restore(net)
        record(len(fit))
        f = HOME / "check.npz"
        check(digest(f) == read_rows("adaptation")[0]["check"])
        with np.load(f) as z:
            for k, v in results.items():
                check(np.array_equal(v, z[k]))
        print("verified", action, len(fit), len(checkset), flush=True)
        return
    opt, params = enroll(net)
    net.train()
    steps = []
    total = 0
    elapsed = 0.0
    for i, ids in enumerate(fit):
        t = clock()
        lr = peak(i, len(fit))
        loss, norm, pad = step(net, opt, params, d, ids, lr)
        used = clock() - t
        elapsed += used
        total += len(ids)
        steps.append(
            dict(
                step=i + 1,
                n=len(ids),
                seen=total,
                rate=lr,
                loss=loss,
                norm=norm,
                pieces=int(length[ids].sum()),
                padded=pad,
                seconds=used,
            )
        )
        if i < 3 or (i + 1) % 50 == 0:
            print(
                "step", i + 1, total, round(loss, 4), round(used, 3), round(elapsed, 3), flush=True
            )
        if i + 1 in targets:
            record(i + 1)
        if action == "pilot" and i == 5:
            check(np.isfinite([loss, norm]).all())
            print("pilot", len(steps), total, elapsed, flush=True)
            return
    check(
        total == 49942
        and len(results) == 4
        and all(np.isfinite([s["norm"], s["loss"]]).all() for s in steps)
    )
    h = save(HOME / "check.npz", results)
    weights = {k: v.detach().contiguous() for k, v in net.named_parameters() if v.requires_grad}
    if WEIGHTS.exists():
        from safetensors.torch import load_file

        ref = load_file(WEIGHTS)
        check(set(weights) == set(ref) and all(torch.equal(w, ref[k]) for k, w in weights.items()))
    else:
        f = HOME / "adapted.pending"
        save_file(weights, f)
        f.replace(WEIGHTS)
    summary = dict(
        steps=len(fit),
        examples=total,
        seed=SEED,
        pieces=sum(v["pieces"] for v in steps),
        padded=sum(v["padded"] for v in steps),
        seconds=elapsed,
        parameters=sum(w.numel() for w in weights.values()),
        bytes=WEIGHTS.stat().st_size,
        sha=digest(WEIGHTS),
        check=h,
        torch=torch.__version__,
    )
    for name, data in (("loss", steps), ("checks", rows), ("adaptation", [summary])):
        write("cumin_" + name, data)
    print("verified", action, len(fit), len(checkset), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
