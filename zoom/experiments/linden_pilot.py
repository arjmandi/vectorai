"""Fixed geometry pilot on training pairs. Test the actual Jacobian and hidden context."""

import sys

import mlx.core as mx
import numpy as np

from src.guten import check
from src.linden import MODES, SEED
from src.linden_data import Panel, schedules, tag
from src.linden_net import Trainer, assign, infer, inputs, rate
from src.pine_reader import loss
from src.poplar_device import arguments
from src.poplar_device import infer as original
from src.rowan_data import FIT
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "LINDEN-PLAN",
        "LINDEN-REPLAY-PLAN",
        "LINDEN-FIT-PLAN",
        "LINDEN-CORE",
        "LINDEN-DEVICE",
        "LINDEN-PILOT-CODE",
        "PINE-INDEX-FIT",
        "PINE-READER",
        "PINE-FIT",
        "POPLAR-CORE",
        "POPLAR-DEVICE",
        "MAPLE-CORE",
        "ROWAN-FIELD-FIT",
    )
    if action == "verify":
        check_seals("LINDEN-PILOT")
    mx.random.seed(SEED)
    item = Panel.load(FIT[0])
    jobs = schedules({FIT[0]: item})[0][:4]
    check({key for key, _, _ in jobs} == {FIT[0]})
    records = []
    for mode in MODES:
        model = Trainer(mode, 4664)
        for k, (_, ix, r) in enumerate(jobs):
            if k == 0:
                ix = ix[:8]
            x, y, pack, path, z = item.batch(mode, ix, r, verify=k == 0)
            assign(model.net, model.state)
            value = infer(model.net, *x)
            reference = original(model.net, *arguments(pack, path, "both", "heat"))
            gap = float(mx.max(mx.abs(reference - value)).item())
            check(k > 0 and mode != "none" or gap == 0)
            if z:
                edited = [v.copy() for v in z]
                # Padding is never a key in later layers and receives no logits eligible for loss.
                for v, valid in zip(edited, (path.first, path.final), strict=True):
                    v[~valid] = 3.0
                alternate = infer(model.net, *inputs(pack, path, edited))
                delta = np.max(np.abs(np.asarray(value) - np.asarray(alternate))[path.final])
                check(delta == 0)
            else:
                delta = 0
            before = float(loss(value, *y).item())

            def inspect(state, x=x, y=y, model=model):
                assign(model.net, state)
                z = infer(model.net, *x)
                return loss(z, *y), z

            (expect, out), deriv = mx.value_and_grad(inspect)(model.state)
            mx.eval(expect, out, deriv)

            def winners(u, mask=path.offer):
                return np.where(mask[:, :, None], np.asarray(u), -1e9).argmax(1)

            difference = float(np.abs(np.asarray(value) - np.asarray(out)).max())
            flips = int(np.any(winners(value) != winners(out), axis=1).sum())
            del deriv
            score, norm, adjoint, state = model.update(k, x, y, receipt=True)
            check(expect.item() == score and norm > 0)
            records.append(
                dict(
                    mode=mode,
                    index=k,
                    seed=SEED,
                    pairs=len(ix),
                    width=r,
                    weights=sum(q.size for q in model.state.values()),
                    rate=rate(k, model.n),
                    changed=gap,
                    pad=float(delta),
                    inference=before,
                    inference_delta=difference,
                    endpoint_changes=flips,
                    loss=score,
                    norm=norm,
                    job=tag(jobs),
                    key=item.key,
                    adjoint=adjoint,
                    state=state,
                )
            )
        print("checked", mode, len(records), records[-1]["loss"], records[-1]["state"], flush=True)
        del model
    name = "linden_pilot"
    if action == "export":
        write(name, records)
    known = table(name)
    for i, (a, b) in enumerate(zip(known, records, strict=True)):
        if a != {k: str(v) for k, v in b.items()}:
            print("mismatch", i, [k for k in a if a[k] != str(b[k])], flush=True)
            raise ArithmeticError("Pilot mismatch")
    print("verified", action, name, len(records), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
