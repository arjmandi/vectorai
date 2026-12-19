"""Local checkpoints and answer-free observations. Serialized input and weight identities."""

import hashlib
import json
from shutil import disk_usage

import numpy as np

from .edge_data import digest
from .tally_data import CHECKPOINT, HOME, STAGES, batch, divide, ordering


def weights(epoch):
    if epoch not in range(1, 5):
        raise ValueError("Check snapshot")
    return HOME / f"weights-{epoch}.safetensors"


def predictions(split, epoch):
    if split not in ("reserve", "valid", "probe") or epoch not in range(1, 5):
        raise ValueError("Check observation")
    return HOME / f"{split}-{epoch}.npz"


def identity(rows):
    return hashlib.sha256("\n".join(x.key for x in rows).encode()).hexdigest()


def snapshot(path, w):
    import mlx.core as mx

    from .tally_model import cast

    p = path.with_suffix(".stage.safetensors")
    out = cast(w, mx.float16)
    mx.save_safetensors(str(p), out, metadata={"initial": CHECKPOINT})
    p.replace(path)
    return digest(path)


def reload(path, w):
    import mlx.core as mx

    x, meta = mx.load(str(path), return_metadata=True)
    if (
        meta.get("initial") != CHECKPOINT
        or x.keys() != w.keys()
        or any(v.shape != w[k].shape for k, v in x.items())
    ):
        raise ValueError("Checkpoint does not match model")
    return x


def resume_store(path, state, history, inventory):
    """Keep the latest completed epoch only when there is space for the staged copy."""
    import mlx.core as mx

    if disk_usage(path.parent).free < 3500 * 1024**2:
        return False
    temp = path.with_suffix(".stage.safetensors")
    all_arrays = {
        p + k: v
        for p, t in [("w.", state.w), ("u.", state.first), ("v.", state.second)]
        for k, v in t.items()
    }
    meta = dict(
        history=history, inventory=inventory, step=state.step, scale=state.scale, initial=CHECKPOINT
    )
    mx.save_safetensors(str(temp), all_arrays, metadata={"record": json.dumps(meta)})
    temp.replace(path)
    return True


def resume_load(path, w, inventory):
    import mlx.core as mx

    from .tally_optim import State

    keys, meta = mx.load(str(path), return_metadata=True)
    data = json.loads(meta["record"])
    if data["initial"] != CHECKPOINT or data["inventory"] != inventory or len(keys) != 3 * len(w):
        raise ValueError("Incompatible incomplete fit")
    arrays = [{k: keys[p + k] for k in w} for p in ("w.", "u.", "v.")]
    if any(v.shape != w[k].shape or v.dtype != mx.float32 for a in arrays for k, v in a.items()):
        raise ValueError("Incompatible tensor in training state")
    if not 0 < data["scale"] <= 64 or data["step"] < 0:
        raise ValueError("Invalid training progression")
    mx.eval(*arrays)
    return State(*arrays, data["step"], data["scale"]), data["history"]


def infer(w, frozen, inputs, limit=3072, stop=12):
    import mlx.core as mx

    from .tally_model import arrays, forward

    order = [i for g in ordering(inputs) for i in g]
    ptr = np.r_[0, np.cumsum([len(x.owner) for x in inputs])]
    depth = STAGES.index(stop) + 1
    scores = np.full((depth, ptr[-1], 2), np.nan, dtype="f")
    heads = np.full((depth, len(inputs), 4), np.nan, dtype="f")
    padded = 0
    for g in divide(inputs, order, limit):
        rows = batch([inputs[i] for i in g])
        padded += rows.ids.size
        out = forward(w, frozen, arrays(rows), stop=stop)
        mx.eval(out)
        all_s = np.stack([np.asarray(x) for x, h in out])
        heads[:, g, :] = np.stack([np.asarray(h) for x, h in out])
        for j, i in enumerate(g):
            scores[:, ptr[i] : ptr[i + 1]] = all_s[:, j, : ptr[i + 1] - ptr[i]]
    if not (np.isfinite(heads).all() and np.isfinite(scores).all()):
        raise ArithmeticError("Missing or nonfinite observation")
    return ptr, scores, heads, padded


def store(path, inputs, inventory, source, ptr, scores, heads):
    if not np.array_equal(np.diff(ptr), [len(r.x.words) for r in inputs]):
        raise ArithmeticError("Word layout changed")
    if scores.shape != (3, ptr[-1], 2) or heads.shape != (3, len(inputs), 4) or ptr[0] != 0:
        raise ValueError("All depths are required")
    if (
        inventory != identity(inputs)
        or not np.isfinite(scores).all()
        or not np.isfinite(heads).all()
    ):
        raise ValueError("Observation identity changed")
    p = path.with_suffix(".stage.npz")
    np.savez(p, ptr=ptr, scores=scores, heads=heads, inventory=inventory, source=source)
    p.replace(path)
    return digest(path)


def load(path, data, source, checksum):
    if checksum != digest(path):
        raise ValueError("Unexpected output")
    with np.load(path) as a:
        if str(a["inventory"]) != identity(data) or str(a["source"]) != source:
            raise ValueError("Input order or snapshot mismatch")
        idx, x, h = a["ptr"], a["scores"], a["heads"]
    if idx[0] != 0 or not np.array_equal(np.diff(idx), [len(t.x.words) for t in data]):
        raise ValueError("Wrong addresses")
    if (
        x.shape != (3, idx[-1], 2)
        or h.shape != (3, len(data), 4)
        or not np.isfinite(x).all()
        or not np.isfinite(h).all()
    ):
        raise ArithmeticError("Incomplete outputs")
    return [
        (x[:, i:j, :], h[:, k, :]) for k, (i, j) in enumerate(zip(idx[:-1], idx[1:], strict=True))
    ]
