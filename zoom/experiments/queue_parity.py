"""Check the quantized pair writer, cropping, and paid reader against separate reference paths."""

import argparse
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np

from src.aperture import Head, encode, restore, save
from src.data import CACHE, squad
from src.fast_field import FastField
from src.lens import Reader
from src.net import Net
from src.queue_reader import load_extra, process, width_input, write_pair
from src.ribbon import cropped

from .aperture_eval import HOME
from .common import write
from .second_head import which


def positions(n):
    rows = []
    rng = np.random.default_rng(7633)
    for part in ("tune", "check", "test", "adv"):
        with np.load(HOME / f"{part}_posterior_main.npz") as f:
            a = f["logit"]
            ptr = f["ptr"]
            ids = f["ids"]
        with np.load(HOME / f"{part}_doc.npz") as f:
            t, d = f["ids"], f["ptr"]
        with np.load(HOME / f"{part}_query.npz") as f:
            words, q = f["ids"], f["ptr"]
        sel = rng.choice(len(ptr) - 1, n, replace=False)
        for width in (64, 96, 128):
            count = 0
            for z in sel:
                i, j = divmod(z, 8)
                doc = ids[i, j]
                query = words[q[i] : q[i + 1]]
                passage = t[d[doc] : d[doc + 1]]
                logs = a[ptr[z] : ptr[z + 1]].astype("f")
                x = width_input(query, passage, j, "w" + str(width), logs)
                y = cropped(query, passage, j, logs, method="single", limit=width + 1)
                assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[2] == y[2]
                count += int(len(passage) > width)
            rows.append(dict(split=part, width=width, n=n, shortened=count, mismatch=0))
            print(rows[-1], flush=True)
    write("queue_parity", rows)


def cpu():
    mx.set_default_device(mx.cpu)
    source = squad("tune")
    rng = np.random.default_rng(43)
    ask = rng.choice(len(source.ids), size=10, replace=False)
    subset = np.unique(
        np.r_[source.labels[ask], rng.choice(len(source.docs), size=54, replace=False)]
    )
    texts = [source.docs[i] for i in subset]
    questions = [source.queries[i] for i in ask]
    encoder, network = Net("bge"), Net("reader")
    h = Head("main")
    enc = FastField("dflow")
    with TemporaryDirectory(dir=CACHE) as name:
        from pathlib import Path

        folder = Path(name)
        size = write_pair(folder, encoder, h, enc, texts)
        assert size > 0
        reader = Reader(folder, encoder, network, h)
        extra = load_extra(name, reader.docs)
        for forecast, actual in [(h, reader.docs), (enc, extra)]:
            direct = encode(encoder, forecast, texts, "doc", batch=24)
            save(direct, folder / "pair_ref.npz", 8)
            ref = restore(folder / "pair_ref.npz")
            assert np.array_equal(ref.spans, actual.spans)
            assert np.array_equal(np.array(ref.code), np.array(actual.code))
        for mode, second in [("single", None), ("dflow", enc)]:
            p = dict(cap=96, weight=0.125, mode="core")
            out, pad = process(reader, questions, p, which(mode), second, extra, batch=10)
            paid = sum(a.tokens for a in out)
            assert paid <= 960 and pad >= paid
            assert all(a.answer and a.answer == texts[a.passage][a.left : a.right] for a in out)
            print(mode, len(out), paid, pad, flush=True)
        for config in [dict(cap=96, option=9), dict(cap=1, option=1)]:
            replies, pad = process(reader, questions, config)
            assert sum(a.tokens for a in replies) <= config["cap"] * len(replies)
            print(config, pad, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=2000)
    args = p.parse_args()
    positions(args.size)
    cpu()
