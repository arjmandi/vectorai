"""Reconstruct the calibration targets from the input matrices before value refits."""

import csv
import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.data import RESULTS
from src.matching import TASKS, match_total, refit, teacher
from src.matching import prepare as fp16
from src.matching_release import check
from src.pursuit import POLICIES, prepare, values
from src.rays_data import HEADS, VOLUMES, calibrate, original
from src.tangent import Memory
from src.tangent_remove import nonnegative
from src.tulip import save
from src.velocity_store import check_seals

from .matching_fit import key, losses
from .matching_parity import preset
from .matching_parity import save as publish
from .matching_storage import pack, unpack
from .pursuit_fit import HOME, read, verify_parity
from .rays_fit import verify_sources


def recover(q, source, chosen, beta):
    records = []
    for i in range(0, len(q), 32):
        m = prepare(q[i : i + 32], source)
        records.append((m.exp[:, chosen].numpy(), m.target, m.total.numpy()))
        del m
    e, y, m = [np.concatenate(x) for x in zip(*records, strict=True)]
    return dict(chosen=chosen, beta=beta, columns=e, target=y, total=m)


def variants(q, src, raw):
    ix, b = raw["chosen"], raw["beta"]
    y = raw["target"]
    k = src.k[ix]
    n = len(src.k)
    a = raw["columns"].astype(float)
    total = raw["total"].astype(float)
    w = n / len(ix)
    scaled = nonnegative(a, total / w) * w
    relative = nonnegative(a / total[:, None], np.ones(len(q)), -7.0, 12.0)
    for label, offset in (
        ("raw", b.astype(float)),
        ("scaled", np.log(scaled)),
        ("relative", match_total(np.log(relative), n)),
        ("uniform", np.full(len(ix), np.log(w))),
    ):
        for name, v in refit(q, y, k, offset, src.v[ix]):
            yield label + "_" + name, Memory(k, offset, v)


def path(p, b, h):
    return HOME / f"{p}-{b}-{h:02d}-writers.npz"


def label(p, rule):
    return "omp_" + p + "_" + rule


def writers(data):
    names = sorted({k.rsplit("_", 1)[0] for k in data})
    out = {}
    for name in names:
        b = {t: data[name + "_" + t] for t in "kbv"}
        check(sum(v.nbytes for v in b.values()) == 33280)
        if "_bf_" in name:
            out[name] = unpack(b)
        else:
            check(all(v.dtype == np.float16 for v in b.values()))
            out[name] = Memory(**b)
    check(len(data) == 3 * len(out))
    return out


def compute(p, b, h, bound):
    start = clock()
    src = original(b, h)
    r = calibrate(h, False, 512)
    dev = np.concatenate([r, 2 * r])
    target = teacher(dev, src)
    work, full, quality, selected, keys = [], {}, {}, {}, {}
    for task in TASKS:
        info, state = read(p, b, h, task)
        check(bound[b, h, task] == info["sha"])
        q = preset(h, task)
        raw = recover(q, src, **state)
        check(key(raw) == info["regenerated"], "different calibration", p, b, h, task)
        ix = raw["chosen"]
        stat = dict(book=b, head=h, policy=p, schedule=task)
        columns = ("ordinary", "double", "z_ordinary", "z_double", "joint")
        try:
            fixed = values(q, raw["target"], src.k[ix], raw["beta"])
            pair = (
                ("paper", fixed),
                ("shift", Memory(fixed.k, match_total(fixed.b, len(src.k)), fixed.v)),
            )
        except (RuntimeError, ValueError):
            pair = (("paper", None), ("shift", None))
        for tag, mem in pair:
            name = label(p, "bf_" + task + "_" + tag)
            okay = mem is not None and float(np.max(abs(mem.v))) < float(
                torch.finfo(torch.bfloat16).max
            )
            if okay:
                data = pack(mem)
                score = losses(dev, target, unpack(data))
                full[name] = data
                keys[name] = name
            else:
                score = [""] * 5
            work.append(
                dict(
                    **stat,
                    fit=tag,
                    valid=int(okay),
                    maximum="" if mem is None else float(abs(mem.v).max()),
                    **dict(zip(columns, score, strict=True)),
                )
            )
        for tag, mem in variants(q, src, raw):
            packet = fp16(mem)
            score = [""] * 5
            if packet is not None:
                name = task + "_" + tag
                score = losses(dev, target, packet)
                quality[name] = score
                selected[name] = vars(packet)
            work.append(
                dict(
                    **stat,
                    fit=tag,
                    valid=int(packet is not None),
                    maximum=float(abs(mem.v).max()),
                    **dict(zip(columns, score, strict=True)),
                )
            )
    for rule, col in (("first", 0), ("second", 1), ("tuned", 4)):
        name = label(p, "fp_" + rule)
        best = min(quality, key=lambda k: (quality[k][col], k))
        full[name] = selected[best]
        keys[name] = best
    data = {name + "_" + k: v for name, a in full.items() for k, v in a.items()}
    check(len(work) == 44 and set(writers(data)) == set(keys))
    return data, keys, work, clock() - start


def run(p, mode):
    check(mode in ("export", "verify", "pilot") and p in POLICIES)
    check_seals("PURSUIT-VALUE", "PURSUIT-" + p.upper() + "-FIT")
    verify_parity(p)
    verify_sources()
    torch.set_num_threads(1)
    with (RESULTS / f"matching_omp_{p}_fit.csv").open() as f:
        bound = {
            (int(r["book"]), int(r["head"]), r["schedule"]): r["sha"] for r in csv.DictReader(f)
        }
    check(len(bound) == 96)
    decisions, rows, costs = [], [], []
    for b in VOLUMES:
        for h in range(HEADS):
            data, keys, trial, elapsed = compute(p, b, h, bound)
            print(p, mode, b, h, len(keys), round(elapsed, 3), flush=True)
            if mode == "pilot":
                return
            at = path(p, b, h)
            check(mode == "export" or at.exists())
            sha = save(at, data)
            rows.extend(trial)
            decisions.extend(
                dict(book=b, head=h, policy=p, record=k, choice=v, sha=sha) for k, v in keys.items()
            )
            costs.append(dict(book=b, head=h, policy=p, seconds=elapsed))
    publish("omp_" + p + "_candidates", rows, mode)
    publish("omp_" + p + "_records", decisions, mode)
    publish("omp_" + p + "_refit_" + mode, costs, "export")


if __name__ == "__main__":
    run(*sys.argv[1:])
