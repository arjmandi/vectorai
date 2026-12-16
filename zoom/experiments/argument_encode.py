"""Encode the complete argument test, independently verifying the role conventions."""

import shutil
import sys
import time

import numpy as np
import sentence_transformers as st
import torch

from safetensors import safe_open
from src.argument_data import D, N, HOME, MODEL, offsets, save, texts, vectors
from src.edge_data import digest
from src.vertex_study import verify
from src.wordpiece import Pieces
from .argument_fetch import fetch


def encoder():
    net = st.MultiVectorEncoder(str(MODEL), device="cpu", local_files_only=True)
    with safe_open(MODEL / "1_Dense/model.safetensors", framework="pt", device="cpu") as f:
        if not torch.equal(net[1].linear.weight, f.get_tensor("linear.weight")):
            raise ValueError("Projection mismatch")
    if (
        net.prompts != {"document": "[unused1]", "query": "[unused0]"}
        or net[0].document_length != 300
        or net[1].linear.weight.shape != (D, 768)
    ):
        raise ValueError("Check loaded settings")
    return net


def inputs(net, kind):
    text = texts(kind)[2]
    book = kind == "document"
    ids, p, clipped = Pieces(MODEL).many(text, book)
    sample = np.unique(np.r_[np.linspace(0, len(text) - 1, 37, dtype=int), np.argmax(np.diff(p))])
    chosen = [text[i] for i in sample]
    encode = net.encode_document if book else net.encode_query
    raw = encode(chosen, batch_size=8, output_value=None, show_progress_bar=False)
    checked = 0
    for i, out in zip(sample, raw, strict=True):
        active = out["attention_mask"].bool()
        delivered = out["input_ids"][active].numpy()
        expected = ids[p[i] : p[i + 1]]
        np.testing.assert_array_equal(delivered, expected)
        checked += len(delivered)
    if not book and (np.any(np.diff(p) != N) or clipped != len(text)):
        raise ValueError("Expected fixed query truncation")
    return (
        text,
        p,
        dict(
            side=kind,
            n=len(text),
            clipped=clipped,
            positions=len(ids),
            checked=len(sample),
            checked_positions=checked,
            maximum=int(np.diff(p).max()),
        ),
    )


def write(net, kind, data):
    text, p, row = data
    path = vectors(kind)
    if path.exists() or shutil.disk_usage(HOME).free < 3 * 1024**3 + int(p[-1]) * 4 * D:
        raise ValueError("Use a fresh destination with sufficient space")
    encode = net.encode_document if kind == "document" else net.encode_query
    file = path.with_suffix(".stage.npy")
    d = np.lib.format.open_memmap(file, mode="w+", dtype="<f4", shape=(int(p[-1]), D))
    norm = 0.0
    t = time.perf_counter()
    for i in range(0, len(text), 384):
        values = encode(
            text[i : i + 384], batch_size=12 if kind == "document" else 32, show_progress_bar=False
        )
        lens = np.array([len(z) for z in values])
        np.testing.assert_array_equal(lens, np.diff(p[i : i + len(values) + 1]))
        block = torch.cat([v.cpu() for v in values], dim=0).numpy()
        if block.dtype != np.float32 or not np.isfinite(block).all():
            raise ArithmeticError("Invalid encoder outputs")
        norm = max(norm, float(np.max(np.abs(np.linalg.norm(block, axis=1) - 1))))
        if norm > 4e-6:
            raise ArithmeticError("Changed normalization")
        d[p[i] : p[i + len(values)]] = block
        print(kind, i + len(values), len(text), round(time.perf_counter() - t, 3), flush=True)
    d.flush()
    del d
    file.replace(path)
    np.save(offsets(kind), p, allow_pickle=False)
    elapsed = time.perf_counter() - t
    return dict(
        **row,
        seconds=elapsed,
        norm_error=norm,
        size=path.stat().st_size,
        sha256=digest(path),
        pointer=digest(offsets(kind)),
        torch=torch.__version__,
        package=st.__version__,
        threads=torch.get_num_threads(),
    )


@torch.inference_mode()
def main(pilot=False):
    torch.set_num_threads(1)
    verify("ARGUMENT.sha256")
    verify("ARGUMENT-ENCODER.sha256")
    fetch()
    net = encoder()
    raw = {k: inputs(net, k) for k in ("query", "document")}
    stats = [r[2] for r in raw.values()]
    if pilot:
        save("inputs", stats)
        print(stats, flush=True)
        return
    verify("ARGUMENT-INPUTS.sha256", ("results/argument_inputs.csv",))
    from src.argument_data import read

    if [{k: str(v) for k, v in r.items()} for r in stats] != read("inputs"):
        raise ValueError("Changed sample or tokenization")
    result = [write(net, k, r) for k, r in raw.items()]
    save("encoding", result)


if __name__ == "__main__":
    main("--pilot" in sys.argv)
