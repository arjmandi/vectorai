"""Train both gradient-field readers with the previous schedule and initial locator."""

import gc
import json
import resource
import sys
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from src.beacon import require
from src.junction_net import MODES, Joint
from src.velocity_store import check_seals

from .common import write
from .feather_train import EPOCHS, FIT, HOME, OUT, SEED, WARM, fingerprint, learn, prepare, validate
from .nearby_data import file_digest
from .reader_replay import records


def path(mode, pilot=False):
    require(mode in MODES, "Unknown equilibrium reader")
    return (HOME if pilot else OUT) / f"junction-{mode}.safetensors"


def verify(history, controls, paired=False):
    fields = ("epoch", "fit", "order", "validation_rows", "positive", "validation")
    if paired:
        fields += ("initial", "parameters")
    require(
        len(history) == len(controls) == EPOCHS
        and all(
            all(str(a[k]) == str(b[k]) for k in fields)
            for a, b in zip(history, controls, strict=True)
        ),
        "Unpaired initial network, sample or validation data",
    )


def run(mode, pilot):
    check_seals("JUNCTION-PLAN", "JUNCTION-CODE", "FEATHER-CODE", "GATHER-FIT", "FEATHER-FIT")
    started = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Joint(mode)
    net.initialize(load_file(str(WARM)))
    initial = fingerprint(net)
    count = sum(x.numel() for x in net.parameters())
    opt = torch.optim.AdamW(
        [
            dict(params=[v for k, v in net.named_parameters() if k.startswith("refine.") == flag])
            for flag in [False, True]
        ],
        lr=0.00045,
        weight_decay=0.025,
    )
    valid = prepare("tune", False)
    rows = valid.train(np.random.default_rng(77), neg=0.4, limit=96 if pilot else 2048)
    rows = rows[np.argsort(valid.d.length[rows[:, 1]], kind="stable")]
    epochs = 1 if pilot else EPOCHS
    name = path(mode, pilot)
    require(pilot or not name.exists(), "Existing fit")
    stamp = None
    best = float("inf")
    history = []
    for epoch in range(epochs):
        shuffle = sha256()
        panels = ["fit"] if pilot else list(rng.permutation(FIT))
        cumulative = 0.0
        seen = 0
        for offset, split in enumerate(panels):
            p = prepare(str(split))
            amount, n = learn(net, opt, p, epoch, offset, len(panels), epochs, rng, pilot, shuffle)
            cumulative += amount
            seen += n
            del p
            gc.collect()
        score = validate(net, valid, rows)
        improved = score["objective"] < best
        if improved:
            best = score["objective"]
            save_file(net.state_dict(), str(name))
            stamp = fingerprint(net)
        result = dict(
            mode=mode,
            epoch=epoch,
            fit=seen,
            objective_fit=cumulative / seen,
            **score,
            improved=int(improved),
            parameters=count,
            initial=initial,
            order=shuffle.hexdigest(),
            validation_rows=sha256(rows.tobytes()).hexdigest(),
            seconds=perf_counter() - started,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        history.append(result)
        print("validation", json.dumps(result), flush=True)
    require(stamp is not None, "No usable epoch")
    net.load_state_dict(load_file(str(name)))
    require(fingerprint(net) == stamp, "Changed chosen parameters")
    result = validate(net, valid, rows)
    require(result["objective"] == best, "Validation did not replay")
    if not pilot:
        verify(history, records("feather_equilibrium"))
        if mode == "exchange":
            verify(history, records("junction_coupled"), paired=True)
        write(
            "junction_" + mode,
            [
                dict(**r, chosen=stamp, bytes=name.stat().st_size, weights=file_digest(name))
                for r in history
            ],
        )


if __name__ == "__main__":
    require(len(sys.argv) in (2, 3) and sys.argv[2:] in ([], ["pilot"]), "Which reader? [pilot]")
    run(sys.argv[1], len(sys.argv) == 3)
