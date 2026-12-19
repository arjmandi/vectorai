"""Direct static competitors for all-channel natural wordpiece states."""

import argparse
import json

import frame_code
import numpy as np
import partition
from budget import Panel
from common import OUTPUT, digest, save_array, save_json, verify
from fit import complete
from lexical_data import ASSETS, HELD, TRAIN, hidden
from lexical_fit import fit_network, write
from lexical_static import alphabet, choose, train_prefix
from particles_data import D, cap_for_book, trajectory
from record import Payload, grid, restore
from static import assign, best, kmeans, mean_record, position_svd, rrse, vq_records

VECTORS = ("mean", "local_vq", "scalar", "svd", "radix", "prefix", "prefix_full")
STATIC = (*VECTORS, "tanh", "sine")
META = OUTPUT / "frame-shared.json"


def frame_panel(book):
    y = trajectory(book)[None]
    n = y.shape[1]
    x = grid(n, 24)
    return Panel(f"whole-{book}", x, y, x, y, 1, n), cap_for_book(book)


def asset_path(key):
    return ASSETS / f"frame-prior-{key}.npy"


def asset(key):
    return verify(asset_path(key), json.loads(META.read_text())[str(key)]["sha256"])


def train():
    info = {}

    def write_prior(key, table, **options):
        dest = asset_path(key)
        save_array(dest, table.astype("<f2"))
        info[str(key)] = {"bytes": dest.stat().st_size, "sha256": digest(dest), **options}

    x = np.concatenate([trajectory(b) for b in TRAIN])
    for k in (5, 6, 7):
        table, _, _ = kmeans(x, k, 19150 + k)
        write_prior(k, table)
    table, curve = train_prefix(x)
    write_prior("prefix", table, curve=curve)
    del x
    y = np.concatenate([hidden(b) for b in TRAIN])
    table, curve = train_prefix(y)
    write_prior("prefix_full", table, curve=curve)
    save_json(META, info)


def controls(book):
    p, cap = frame_panel(book)
    x, n = p.y[0], p.sites
    for name, wire in [
        ("mean", mean_record(p, cap)),
        ("local_vq", best(p, vq_records(p, cap))),
        ("svd", best(p, position_svd(p, cap))),
        ("scalar", best(p, position_svd(p, cap, direct=True))),
    ]:
        write(p.name, name, wire, Payload(wire).used, writer_rrse=rrse(p.y, restore(wire)))
    k = alphabet(n, cap)
    bank = np.load(asset(k)).astype(float)
    ids = assign(x, bank)
    data = partition.create(0, n, D, cap, k, partition.radix(ids, k))
    pred = partition.solve(data, **{f"task0_{k}": bank})[0]
    write(
        p.name,
        "radix",
        data,
        partition.HEADER.size + partition.cost(n, k),
        writer_rrse=rrse(x, pred),
        centers=k,
    )
    for key in ("prefix", "prefix_full"):
        y = x if key == "prefix" else hidden(book)
        bank = np.load(asset(key)).astype(float)
        ids, penalty = choose(y, bank, (cap - frame_code.HEADER.size) * 8)
        data = frame_code.encode(ids, y.shape[1], cap)
        pred = frame_code.decode(data, bank)
        np.testing.assert_array_equal(pred, bank[ids])
        used = frame_code.HEADER.size + frame_code.HEADER.unpack_from(data)[-2]
        write(
            p.name, key, data, used, writer_rrse=rrse(y, pred), centers=len(bank), penalty=penalty
        )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("stage", choices=("train", "controls", "networks"))
    args = q.parse_args()
    if args.stage == "train":
        train()
    else:
        for b in HELD:
            if args.stage == "controls":
                controls(b)
            else:
                p, cap = frame_panel(b)
                for k in ("tanh", "sine"):
                    if not complete(p.name, cap, k):
                        fit_network(p, cap, k, None)
