"""Local checkpoints and answer-only service output for the short reader."""

import mlx.core as mx
import numpy as np

from .address_kernel import kernel
from .edge_data import digest
from .outside_data import HOME, KINDS, STAGES, WIDTHS
from .outside_field import prepare
from .outside_model import BASE, forward, storage
from .outside_optim import EPOCHS

COLS = (
    "begin",
    "end",
    "peak",
    "null",
    "margin",
    "null_start",
    "null_end",
    "left_start",
    "left_end",
    "right_start",
    "right_end",
    "entropy_start",
    "entropy_end",
    "logz_start",
    "logz_end",
    "start_margin",
    "end_margin",
)


def checkpoint(kind, epoch):
    if kind not in KINDS or epoch not in range(1, EPOCHS + 1):
        raise ValueError("Check snapshot")
    return HOME / f"{kind}-{epoch}.safetensors"


def identity(kind, epoch):
    return dict(base=BASE, kind=kind, epoch=str(epoch))


def save(kind, epoch, w):
    path = checkpoint(kind, epoch)
    staged = path.with_suffix(".stage.safetensors")
    mx.save_safetensors(str(staged), storage(w, mx.float16), metadata=identity(kind, epoch))
    staged.replace(path)
    return digest(path)


def load(kind, epoch, expected=None):
    path = checkpoint(kind, epoch)
    w, meta = mx.load(str(path), return_metadata=True)
    if meta != identity(kind, epoch):
        raise ValueError("Check model provenance")
    if expected is not None:
        if w.keys() != expected.keys() or any(v.shape != expected[k].shape for k, v in w.items()):
            raise ValueError("Incompatible model structure")
    return w


def law(scores, batch):
    """Probabilities at native temperature. Inapplicable side marks have zero mass."""
    n, t = batch.ids.shape
    if scores.shape != (n, t + 2, 2) or not np.isfinite(scores).all():
        raise ValueError("Check model logits")
    ok = np.column_stack([batch.visible, batch.left > 0, batch.left + batch.size < batch.n])
    ok[:, 0] = True
    x = np.where(ok[:, :, None], scores, -np.inf)
    largest = x.max(1)
    w = np.exp(x - largest[:, None])
    z = w.sum(1)
    return w / z[:, None], np.log(z) + largest


def summarize(scores, batch):
    """Only addresses and forecast diagnostics, with no passage strings or gold."""
    n, m = batch.ids.shape
    h, z = law(scores, batch)
    raw = kernel().decode(
        np.ascontiguousarray(scores[:, :m], dtype="f"), batch.regions(np.zeros(n, dtype="i")), 30
    )
    entropy = -(h * np.log(h.clip(min=1e-30))).sum(1)
    peaks = np.partition(h, -2, axis=1)[:, -2:]
    return np.column_stack(
        [raw[:, 1:], h[:, 0], h[:, -2], h[:, -1], entropy, z, peaks[:, -1] - peaks[:, -2]]
    ).astype("f")


def estimate(study, w, frozen, kind, take, mode, batch_size=32, stop=12, all_exits=True):
    """Measure each requested pair once. Optionally read the intermediate head too."""
    if stop not in STAGES or batch_size < 1 or take.ndim != 1 or not len(take):
        raise ValueError("Invalid inference assignment")
    mode = np.broadcast_to(mode, take.shape)
    q, _, width = study.frame.dimensions(take, np.asarray(WIDTHS)[mode])
    order = np.argsort(q + width, kind="stable")
    exits = [j for j in STAGES if j == stop or (all_exits and j < stop)]
    result = np.empty((len(take), len(exits), len(COLS)), dtype="f")
    work = 0
    for start in range(0, len(order), batch_size):
        j = order[start : start + batch_size]
        b = study.pack(take[j], mode[j])
        work += b.ids.size
        data = prepare(b, study.bank, kind)
        out, _ = forward(w, frozen, data, stop=stop, all_exits=all_exits)
        mx.eval(out)
        for k, logits in enumerate(out):
            result[j, k] = summarize(np.asarray(logits), b)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite predicted grade inputs")
    return result, int(work)


def char_positions(study, take, scores, slots):
    """Convert each [begin,end) token quote to its original UTF-8 string character offsets."""
    left = scores[..., 0].astype(int)
    right = scores[..., 1].astype(int)
    d = study.frame
    doc = d.j[take].reshape((len(take),) + (1,) * (left.ndim - 1))
    first = d.d.ptr[doc]
    if np.any((left < 0) | (left >= right) | (first + right > d.d.ptr[doc + 1])):
        raise ValueError("Invalid token quote")
    return slots[first + left, 0], slots[first + right - 1, 1]
