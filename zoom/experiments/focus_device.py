"""Independent PyTorch check of adaptive MLX prediction, pack masks and every selected quotation."""

import argparse

import mlx.core as mx
import numpy as np
import torch

from src.address_kernel import kernel
from src.focus_device import Forward, Future
from src.focus_path import Focus, pack
from src.inside_route import join
from src.inside_service import Schedule, features
from src.net import Net

from .common import write
from .focus_check import Ordered, candidates
from .inside_data import Capture
from .inside_fit import model


def check(r, y, z, where, fast):
    a = kernel().decode(y, r, 30)
    b = kernel().decode(z, r, 30)
    active = [(i, j) for i, s, t, _, _ in r for j in [0, *range(s, t)]]
    q, h = np.array(active).T
    error = np.abs(y[q, h] - z[q, h])
    worst = float(error.max())
    changed = int((a[:, :3] != b[:, :3]).any(1).sum())
    if not np.isfinite(worst) or worst > (0.25 if fast else 5e-4):
        raise ArithmeticError((where, worst, changed))
    return dict(
        case=where, n=len(r), active=len(q), worst=worst, mean=error.mean(), changed=changed
    )


def next_step(net, fn, layout, initial, logs, group, rule, early, device):
    trace = {}
    values, price = fn.run(layout, logs, initial, record=trace)
    truth = kernel().decode(early, layout.regions, 30)
    stop = rule.gate().decide(truth, initial)
    take = np.flatnonzero(~stop)
    if rule.width:
        padded = []
        for i, s, t, _, u in layout.regions:
            arr = np.zeros((u + t - s, 2), "f")
            arr[u:] = early[i, s:t]
            padded.append(arr)
        # Recompute the entire input down to the last layer, with all specified cuts.
        later = pack(group, padded, rule.cut())
        complete = kernel().decode(net(later, True), later.regions, 30)
    else:
        complete = kernel().decode(net(layout, True), layout.regions, 30)
    ref = join(truth, stop, complete[take])
    comparison = check(layout.regions, early, trace["guess"], "head_" + rule.kind, device)
    a = int((trace["stop"] != stop).sum())
    b = int((ref[:, :3] != values[:, :3]).any(1).sum())
    if not device and (a or b):
        raise ArithmeticError((rule, a, b))
    assert price["exited"] == trace["stop"].sum()
    return dict(
        **comparison,
        stage=rule.layer,
        exits=int(stop.sum()),
        rejected=int((~stop).sum()),
        gates=a,
        replies=b,
    )


@torch.inference_mode()
def run(device, n):
    fast = device == "gpu"
    mx.set_default_device(mx.gpu if fast else mx.cpu)
    torch.set_num_threads(2)
    source = Ordered(128, take=1)
    i, j, _, g, logits = source.batches[0]
    group, logs = g[:n], logits[:n]
    initial = source.head[i[:n], j[:n], :2]
    base = Net("reader", mx.float16 if fast else mx.float32)
    net = Capture()
    forward = Forward(base)
    pool = candidates()
    rows = []
    for key in (
        "narrow_32",
        "keep_6_32",
        "path_2_6_48",
        "variable_6_10",
        "peak_4_32",
        "drop_sample",
        "uncut",
    ):
        rule = pool[key] if key in pool else Focus((3,), ((32,),), False)
        layout = pack(group, logs, rule)
        ref = net(layout, rule.bridge)
        rows.append(
            dict(
                **check(layout.regions, ref, forward(layout, rule.bridge), key, fast),
                stage=12,
                exits=0,
                rejected=n,
                gates=0,
                replies=0,
            )
        )
        print(rows[-1], flush=True)
    ref_states = dict(net.states)
    prior = features(layout, logs)
    for k, kind, epoch, size, way in (
        (4, "input", 8, 32, "never"),
        (6, "flow", 4, 32, "strong"),
        (8, "token", 16, 0, "same"),
        (4, "joint", 8, 0, "always"),
        (8, "input", 16, 48, "strong"),
    ):
        policy = Schedule(k, kind, epoch, size, way, 12, 1)
        forecast = model(k, kind, epoch)
        y = forecast(ref_states[k], torch.from_numpy(prior)).numpy()
        fn = Future(base, policy)
        rows.append(next_step(net, fn, layout, initial, logs, group, policy, y, fast))
        print(rows[-1], flush=True)
    write("focus_device_" + device, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--n", type=int, default=32)
    a = p.parse_args()
    run(a.device, a.n)
