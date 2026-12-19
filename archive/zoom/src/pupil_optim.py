"""Share optimization steps across the three small encoders. Keep receipt of each epoch."""

import json
from shutil import disk_usage

import mlx.core as mx

from .edge_data import digest
from .outside_model import BASE
from .pupil_data import SEED
from .pupil_law import MODES
from .pupil_model import SHAPE, objective
from .tally_model import cast
from .tally_optim import ROWS, State

LIMIT = 3072


class Fit(State):
    def gradient(self, frozen, batches, shape=SHAPE, dtype=mx.float16):
        n = sum(len(v[8]) for v, _, _ in batches)
        if not n or len(batches) > ROWS or len({kind for _, _, kind in batches}) != 1:
            raise ValueError("Check batch sizes and treatment")
        factor = self.scale / n
        fn = mx.value_and_grad(objective)
        agg = None
        loss = 0.0
        metrics = 0.0
        for i, (rows, t, kind) in enumerate(batches):
            key = mx.random.key(SEED + ROWS * (1 + self.step) + i)
            x = tuple(map(mx.array, rows))
            target = None if t is None else tuple(map(mx.array, t))
            (value, h), g = fn(
                self.w, frozen, x, target, kind, key, factor, shape=shape, dtype=dtype
            )
            agg = g if agg is None else {k: y + agg[k] for k, y in g.items()}
            loss += value
            metrics += h
            del g
            mx.eval(agg, loss, metrics)
        norm = mx.sqrt(mx.sum(mx.stack([mx.sum(x * x) for x in agg.values()])))
        return float(loss) / self.scale, metrics / n, float(norm) / self.scale, agg

    def train(self, frozen, batches, total, shape=SHAPE, dtype=mx.float16):
        return super().train(frozen, batches, total, shape, dtype)


def snapshot(path, w, kind, epoch):
    if kind not in MODES or epoch not in range(1, 5):
        raise ValueError("Check configuration")
    tmp = path.with_suffix(".stage.safetensors")
    mx.save_safetensors(
        str(tmp), cast(w, mx.float16), metadata=dict(initial=BASE, kind=kind, epoch=str(epoch))
    )
    tmp.replace(path)
    return digest(path)


def reload(path, w, kind, epoch):
    table, meta = mx.load(str(path), return_metadata=True)
    if (
        meta != dict(initial=BASE, kind=kind, epoch=str(epoch))
        or table.keys() != w.keys()
        or any(x.shape != w[k].shape for k, x in table.items())
    ):
        raise ValueError("Different snapshot")
    return table


def checkpoint(path, state, history, inventory):
    if disk_usage(path.parent).free < 3000 * 1024**2:
        return False
    tmp = path.with_suffix(".stage.safetensors")
    all_arrays = {
        p + k: v
        for p, t in [("w.", state.w), ("u.", state.first), ("v.", state.second)]
        for k, v in t.items()
    }
    meta = dict(
        history=history, inventory=inventory, step=state.step, scale=state.scale, initial=BASE
    )
    mx.save_safetensors(str(tmp), all_arrays, metadata={"record": json.dumps(meta)})
    tmp.replace(path)
    return True


def restore(path, w, inventory):
    all_arrays, meta = mx.load(str(path), return_metadata=True)
    record = json.loads(meta["record"])
    if record["inventory"] != inventory or record["initial"] != BASE:
        raise ValueError("Different inputs")
    values = []
    for p in ("w.", "u.", "v."):
        column = {k: all_arrays[p + k] for k in w}
        if any(col.shape != w[k].shape or col.dtype != mx.float32 for k, col in column.items()):
            raise ValueError("Wrong restart shape or precision")
        values.append(column)
    return Fit(*values, step=record["step"], scale=record["scale"]), record["history"]
