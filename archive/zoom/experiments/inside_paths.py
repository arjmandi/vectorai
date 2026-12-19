"""Collect every continuation on the development orders. Compare on identical batches."""

import json
import sys
import time

import numpy as np
import torch

from src.address_kernel import kernel
from src.focus_path import Focus, pack

from .common import write
from .focus_check import BATCH, Ordered
from .focus_cpu import Reference
from .inside_data import LAYERS, Data, split_folder
from .inside_score import CHOICE, WIDTHS, name

HOME = split_folder("check")


def methods():
    settings = json.loads(CHOICE.read_text())
    for k in LAYERS:
        selected = settings["first"][str(k)]["kind"]
        for kind, epoch in sorted(settings["each"][str(k)].items(), key=lambda z: z[0] != selected):
            widths = WIDTHS if kind == selected else (32,)
            yield k, kind, epoch, widths


def gather(ordered):
    inputs = []
    keys = []
    batches = []
    for i, j, _w, group, _ in ordered.batches:
        order = np.argsort([len(entry[0]) for entry in group], kind="stable")
        batches.extend([len(inputs) + order[t : t + BATCH] for t in range(0, len(order), BATCH)])
        keys.extend(zip(ordered.rows[i], j, strict=True))
        inputs.extend(group)
    return inputs, np.asarray(keys), batches


def substitute(work, guess, ptr):
    logs = []
    for (_, _, [(s, t, _, offset)]), a, b in zip(work, ptr[:-1], ptr[1:], strict=True):
        if b - a != t - s + 1:
            raise ValueError("Check aligned prediction")
        z = np.zeros((offset + t - s, 2), "f")
        z[offset:] = guess[a + 1 : b]
        logs.append(z)
    return logs


def price(shape, transition):
    # Constant unit is d^2 multiplications. d = 384.
    a = shape.astype(float)
    b = transition.astype(float)
    return 9 * a + 3 * b + 2 * a * b / 384.0


def evaluate(net, work, batches, rule, logs):
    numbers = np.empty((len(work), 6), "f")
    seen = np.empty((len(work), 2), "i")
    charged = np.zeros((len(work), 12))
    size = np.zeros(len(work), "i")
    for take in batches:
        layout = pack([work[j] for j in take], [logs[j] for j in take], rule)
        out = net(layout, rule.bridge)
        r = layout.regions
        numbers[take] = kernel().decode(out, r, 30)
        seen[take, 0] = r[:, 4]
        seen[take, 1] = r[:, 4] + r[:, 2] - r[:, 1]
        charged[take] = price(layout.shapes, layout.transitions)
        size[take] = layout.ids.shape[1]
    return dict(raw=numbers, seen=seen, cost=charged, before=size)


def shifted(calls, origin, keys):
    ids = calls.copy()
    ids[:, 0] = keys[:, 1]
    ids[:, 1:3] += origin[:, None]
    return ids


def run(pilot=False):
    from .inside_score import readings

    source = Ordered(128)
    net = Reference()
    work, keys, batches = gather(source)
    data = Data("check")
    assert np.array_equal(keys, data.address)
    assert np.array_equal(data.orig, [v[2][0][3] for v in work])
    truth = shifted(readings(data, data.label)[0], data.orig, keys)
    trial = HOME / "paths"
    trial.mkdir(exist_ok=True)
    records = []
    if pilot:
        n = len(source.batches[0][0])
        batches = [t for t in batches if (t < n).all()]
        assert sum(map(len, batches)) == n
        work = work[:n]
    before = time.perf_counter()
    blank = [np.empty((len(v[0]) + v[2][0][3], 2), "f") for v in work]
    baseline = evaluate(net, work, batches, Focus(), blank)
    changes = (baseline["raw"][:, 1:3] != truth[: len(work), 1:3]).any(1)
    if changes.mean() > 0.001:
        raise ArithmeticError("Reference answers diverged")
    print(
        "full",
        len(work),
        changes.sum(),
        abs(baseline["raw"] - truth[: len(work)]).max(),
        round(time.perf_counter() - before, 3),
        flush=True,
    )
    if not pilot:
        np.savez(trial / "uncut.npz", **baseline)
    choices = methods() if not pilot else [(4, "address", 0, (32,))]
    masks = data.ptr[: len(work) + 1]
    for k, kind, epoch, sizes in choices:
        key = name(k, kind, epoch)
        guess = data.prior if pilot else np.load(HOME / f"guess-{key}.npy")
        logs = substitute(work, guess, masks)
        for size in sizes:
            start = time.perf_counter()
            mode = f"{key}_{size}"
            path = trial / f"{mode}.npz"
            rule = Focus((k,), ((size,),))
            if not pilot and path.exists():
                with np.load(path) as f:
                    result = dict(f)
                    seconds = float(result["seconds"])
            else:
                result = evaluate(net, work, batches, rule, logs)
                seconds = time.perf_counter() - start
                if not pilot:
                    np.savez(path, **result, seconds=seconds)
            first = baseline["raw"]
            possible = (result["seen"][:, 0] <= first[:, 1]) & (result["seen"][:, 1] >= first[:, 2])
            changed = (result["raw"][:, 1:3] != first[:, 1:3]).any(1)
            assert np.all(changed | possible)
            assert np.array_equal(result["raw"][:, 0], keys[: len(work), 1])
            row = dict(
                name=mode,
                layer=k,
                kind=kind,
                epoch=epoch,
                width=size,
                pairs=len(work),
                retained=possible.mean(),
                changed=changed.mean(),
                changed_visible=(possible & changed).mean(),
                proxy=result["cost"].sum() / baseline["cost"].sum(),
                seconds=seconds,
            )
            print(
                mode,
                *(
                    round(row[col], 5)
                    for col in ("retained", "changed", "changed_visible", "proxy", "seconds")
                ),
                flush=True,
            )
            records.append(row)
            write("inside_paths_pilot" if pilot else "inside_paths", records)


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] not in ("pilot", "check"):
        raise ValueError("Use selection orders only")
    run(sys.argv[1] == "pilot")
