"""Training-only semi-local surfaces, independent sentence descriptors for inference."""

import argparse
import time

import numpy as np
import orjson

from src.alignment import check, truth
from src.edit_features import predict_arrays
from src.overview import tokens

from .alignment_data import parts
from .common import write
from .edit_build import features
from .edit_data import FIT
from .ladder_data import ROOT, VALID

GRID = 32
AREA = ROOT / "alignment"


def file(part, labels=False):
    return AREA / (("truth-" if labels else "source-") + part + ".npz")


def sentence(doc, obs):
    """No references or lengths of reference text enter the design."""
    size = doc.group.length
    offset = np.r_[0, size.cumsum()[:-1]]
    if np.any(size < 1) or size.sum() != len(obs.word):
        raise ValueError("Missing words")
    loc = obs.sentence
    word = obs.word.astype("f")
    signal = predict_arrays(obs).reshape(len(word), -1)

    def mean(x):
        return np.add.reduceat(x, offset, axis=0) / size[:, None]

    total = np.add.reduceat(signal, offset, axis=0)
    top = np.maximum.reduceat(signal, offset, axis=0)
    a = np.stack([total, mean(signal), top], 1)
    summary = total.reshape(len(size), 6, 3, 4).mean(1).reshape(len(size), -1)
    priority = summary[:, ::4]
    z = (priority - priority.mean(0)) / priority.std(0).clip(min=0.001)
    maxima = priority - priority.max(0, keepdims=True)
    rank = np.argsort(np.argsort(-priority, axis=0, kind="stable"), axis=0, kind="stable")
    amount = np.array([len(tokens(s)) for s in doc.sentences])
    x = np.column_stack(
        [
            amount,
            size,
            loc,
            summary,
            z,
            maxima,
            np.log1p(rank),
            mean(word),
            np.maximum.reduceat(word, offset, axis=0),
            a.reshape(len(size), -1),
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("Invalid descriptor")
    return x.astype("f")


def collect(part, quick=False):
    start = time.perf_counter()
    observations = []
    names = []
    labels = []
    sizes = []
    training = part in FIT
    if training:
        items = orjson.loads((ROOT / f"train-{part}.json").read_bytes())
    label = 0.0
    for doc, obs in features(part):
        x = sentence(doc, obs)
        observations.append(x)
        names.append(doc.identifier)
        if training:
            now = time.perf_counter()
            targets = items[doc.i]
            if targets["id"] != doc.identifier:
                raise ValueError("Incorrect pair")
            sources = [tokens(s) for s in doc.sentences]
            reference = [tokens(s) for s in targets["targets"]]
            h = np.stack([truth(sources, y, GRID) for y in reference], axis=1)
            check(h)
            if np.any(h[:, :, 0].sum(-1) > x[:, 0, None]) or np.any(h > 65535):
                raise ValueError("Overflow")
            sizes.append(list(map(len, reference)))
            labels.append(h.astype("u2"))
            label += time.perf_counter() - now
        if quick and doc.i == 3:
            break
    ptr = np.r_[0, np.cumsum(list(map(len, observations)))]
    names = np.array(names)
    a = np.concatenate(observations)
    seconds = time.perf_counter() - start
    if not quick:
        np.savez(file(part), names=names, ptr=ptr, x=a)
        if training:
            z = np.concatenate(labels)
            dtype = "u1" if z.max() <= 255 else "u2"
            np.savez_compressed(
                file(part, True), names=names, ptr=ptr, size=np.array(sizes), h=z.astype(dtype)
            )
    return dict(
        part=part,
        articles=len(names),
        units=len(a),
        width=a.shape[1],
        training=training,
        scan=seconds - label,
        labels=label,
        total=time.perf_counter() - start,
        source=a.nbytes,
        bytes=0 if quick or not training else file(part, True).stat().st_size,
    )


def read(part, labels=False):
    if labels and part not in FIT:
        raise ValueError("Only training papers have available surfaces")
    with np.load(file(part, labels)) as f:
        return dict(f)


def run(phase):
    AREA.mkdir(exist_ok=True)
    sources = {"pilot": FIT[:1], "fit": [*FIT, *VALID]}
    log = []
    for part in parts() if phase == "test" else sources[phase]:
        v = collect(part, phase == "pilot")
        print(v, flush=True)
        log.append(v)
        if phase != "pilot":
            write("alignment_design_" + phase, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["pilot", "fit", "test"])
    run(p.parse_args().phase)
