"""Train the four competing readers, selecting a single snapshot on tune only."""

import argparse
import csv
from time import perf_counter

import mlx.core as mx
import numpy as np

from src.data import CACHE, RESULTS, squad
from src.edge_data import digest
from src.outside_data import FIT, HOME, KINDS, STAGES, WIDTHS
from src.outside_io import char_positions, checkpoint, estimate, load, save
from src.outside_model import SEED, base
from src.outside_optim import EPOCHS, Trainer, schedule, training
from src.outside_set import Study, prepared, source

from .common import score, write

ORDER = ("decay", "average", "plain", "local")


def inputs(names):
    with (RESULTS / "outside_inputs.csv").open() as f:
        hashes = {row["panel"]: row["sha256"] for row in csv.DictReader(f)}
    for name in names:
        if digest(prepared(name)) != hashes[name]:
            raise ValueError(f"{name} input changed")


def ranking(name, study):
    with np.load(CACHE / "checks" / f"{name}-input.npz") as f:
        ids = f["ids"]
        prior = f["prior"]
        rows = f["rows"]
    if not np.array_equal(ids.ravel(), study.frame.j) or not np.array_equal(
        np.repeat(rows, ids.shape[1]), study.frame.i
    ):
        raise ValueError("Check ranks")
    order = np.argmax(prior + 2 * study.anchor[:, 2].reshape(ids.shape), axis=1)
    return np.arange(len(order)) * ids.shape[1] + order


def grade(panel, moments, take, truth, slots, offsets):
    """No answer text is written. One access for every request and exit."""
    f = panel.frame
    i, j = f.i[take], f.j[take]
    first = slots[f.d.ptr[j, None] + offsets, 0]
    with np.load(source("tune", "labels")) as labels:
        positions = labels["bounds"][i]
        np.testing.assert_array_equal(labels["labels"][i], truth.labels[i])
    hit = truth.labels[i] == j
    results = []
    for mode, scores in moments:
        a, b = char_positions(panel, take, scores, slots)
        left = first[:, mode]
        sizes = f.dimensions(take, WIDTHS[mode])[2]
        right = slots[f.d.ptr[j] + offsets[:, mode] + sizes - 1, 1]
        begin, end = positions[:, :, :2].transpose(2, 0, 1)
        available = hit & ((begin >= left[:, None]) & (end <= right[:, None]) & (end > begin)).any(
            1
        )
        for k, depth in enumerate(STAGES):
            answers = np.asarray(
                [
                    score(truth.docs[d][lo:hi], truth.refs[q])
                    for q, d, lo, hi in zip(i, j, a[:, k], b[:, k], strict=True)
                ]
            )
            z = scores[:, k]
            correct = hit & ((a[:, k, None] == begin) & (b[:, k, None] == end)).any(1)
            results.append(
                dict(
                    width=WIDTHS[mode],
                    depth=depth,
                    n=len(i),
                    source=int(hit.sum()),
                    inside=int(available.sum()),
                    location=int(correct.sum()),
                    em=answers[:, 0].mean(),
                    f1=answers[:, 1].mean(),
                    supported=(answers[:, 1] * hit).mean(),
                    hidden=z[:, 7:11].sum(1).mean() / 2,
                    absent=z[:, 5:7].mean(),
                )
            )
    return results


def validate(kind, epoch, w, frozen):
    start = perf_counter()
    panel = Study.load(("tune",), supervised=False)
    take = ranking("tune", panel)
    weights = load(kind, epoch, w)
    calls = []
    for mode in (1, 3):
        value, _ = estimate(panel, weights, frozen, kind, take, mode)
        calls.append((mode, value))
    if len(take) != 3072:
        raise ValueError("Wrong selection traffic")
    with np.load(source("tune", "doc")) as docs:
        slots = docs["slots"]
    result = grade(panel, calls, take, squad("tune"), slots, panel.starts[take])
    summary = np.mean([v["f1"] for v in result])
    print(
        "reserve",
        kind,
        epoch,
        len(take),
        round(summary, 5),
        round(perf_counter() - start, 3),
        flush=True,
    )
    return [dict(kind=kind, epoch=epoch, selection=summary, **v) for v in result]


def train_epoch(kind, epoch, trainer, frozen, data, groups, total, pilot=False):
    begin = perf_counter()
    hist = np.zeros((2, 3))
    pad = seen = queries = skipped = active = 0
    count = np.zeros(len(WIDTHS), int)
    norm = []
    for step, (take, mode) in enumerate(groups, 1):
        batch, frame, y = training(data, kind, take, mode)
        loss, stats, g, tries = trainer.advance(frozen, frame, y, total)
        norm.append(g)
        hist += stats
        count += np.bincount(mode, minlength=len(WIDTHS))
        pad += batch.ids.size
        seen += int((batch.size + batch.offset + 1).sum())
        skipped += tries - 1
        queries += len(take)
        active += int(data.targets.valid[take].sum())
        if pilot or step in (1, 5, 20, len(groups)) or step % 200 == 0:
            print(
                "step",
                kind,
                epoch,
                step,
                len(groups),
                round(perf_counter() - begin, 3),
                pad,
                round(loss, 4),
                round(g, 3),
                trainer.scale,
                skipped,
                round(mx.get_peak_memory() / 1e9, 3),
                flush=True,
            )
    seconds = perf_counter() - begin
    dist = hist / max(1, queries)
    if active:
        dist[:, 1] = hist[:, 1] / active
    return dict(
        kind=kind,
        epoch=epoch,
        seed=SEED,
        pairs=queries,
        aligned=active,
        updates=len(groups),
        step=trainer.step,
        **{f"w{w}": int(n) for w, n in zip(WIDTHS, count, strict=True)},
        tokens=seen,
        padded=pad,
        seconds=seconds,
        scale=trainer.scale,
        retries=skipped,
        mean_norm=np.mean(norm),
        max_norm=max(norm),
        peak=mx.get_peak_memory(),
        early_loss=dist[0, 0],
        early_hard=dist[0, 1],
        early_kl=dist[0, 2],
        final_loss=dist[1, 0],
        final_hard=dist[1, 1],
        final_kl=dist[1, 2],
    )


def chosen(scores):
    option = {}
    for row in scores:
        key = row["epoch"]
        value = row["selection"]
        if not np.isfinite(value) or (key in option and option[key] != value):
            raise ValueError("Invalid snapshot score")
        option[key] = value
    if set(option) != set(range(1, EPOCHS + 1)):
        raise ValueError("Missing pass")
    return min(option, key=lambda k: (-option[k], k))


def fit(kind, pilot):
    started = perf_counter()
    names = ("fit",) if pilot else FIT
    inputs(names if pilot else (*names, "tune"))
    data = Study.load(names)
    w, frozen = base(kind)
    trainer = Trainer.initial(w)
    logs = []
    scores = []
    print("ready", kind, len(data.frame.i), round(perf_counter() - started, 3), flush=True)
    for epoch in range(1, EPOCHS + 1):
        groups = schedule(data.frame, epoch)
        total = len(groups) * EPOCHS
        if pilot:
            groups = groups[:8]
        mx.reset_peak_memory()
        record = train_epoch(kind, epoch, trainer, frozen, data, groups, total, pilot)
        if pilot:
            write("outside_pilot_" + kind, [record])
            return
        assert trainer.step == len(groups) * epoch and record["pairs"] == len(data.frame.i)
        # Keep each served snapshot in the exact precision used for validation.
        checksum = save(kind, epoch, trainer.w)
        logs.append(dict(**record, bytes=checkpoint(kind, epoch).stat().st_size, sha256=checksum))
        scores.extend(validate(kind, epoch, trainer.w, frozen))
        write("outside_fit_" + kind, logs)
        write("outside_choice_" + kind, scores)
        mx.clear_cache()
    epoch = chosen(scores)
    wall = perf_counter() - started
    write(
        "outside_selected_" + kind,
        [
            dict(
                kind=kind,
                epoch=epoch,
                selection=next(v["selection"] for v in scores if v["epoch"] == epoch),
                total_seconds=wall,
                sha256=logs[epoch - 1]["sha256"],
            )
        ],
    )
    print("selected", kind, epoch, round(wall, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    HOME.mkdir(exist_ok=True, parents=True)
    fit(args.kind, args.pilot)
