"""Fixed precision controls for the Appendix C settings, before question evaluation."""

import json
import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.matching import SELECTORS, TASKS, compact, match_total, select, survey, tensor
from src.matching_release import WORK, check, verify
from src.rays_data import HEADS, VOLUMES, original
from src.tangent import Memory
from src.velocity_store import check_seals

from .matching_fit import key, ready
from .matching_parity import preset, save
from .rays_fit import verify_sources


def pack(memory):
    def entry(a):
        u = tensor(a).to(torch.bfloat16)
        check(torch.isfinite(u).all().item())
        return u.view(torch.uint16).numpy()

    data = {x: entry(getattr(memory, x)) for x in "kbv"}
    check(sum(v.nbytes for v in data.values()) == 33280)
    return data


def unpack(data):
    def value(x):
        a = data[x]
        check(a.dtype == np.uint16)
        return torch.from_numpy(a).view(torch.bfloat16).float().numpy()

    return Memory(*(value(x) for x in "kbv"))


def encode(b, h):
    earlier, _ = ready(b, h)
    t0 = clock()
    source = original(b, h)
    data = {}
    audit = []
    seed = 330100 + 100 * b + h
    for task in TASKS:
        started = clock()
        stats = survey(preset(h, task), source)
        scanned = clock()
        for method in SELECTORS:
            begin = clock()
            idx = select(stats, source, method, 256)
            sought = next(
                r
                for r in earlier["logs"]
                if r["schedule"] == task and r["method"] == method and r["width"] == 256
            )
            check(key({"ids": idx.astype("<i8")}) == sought["selection"])
            selected = clock()
            # "surgeon" here selects the exp(+/-3) multiplier bounds. The index set
            # is determined separately and never changes with these bounds.
            variants = [("paper", "surgeon")]
            if method == "rms":
                variants.extend([("demo", "rms")])
            for j, (label, bounds) in enumerate(variants):
                at = clock()
                memory = compact(stats, source, idx, bounds, seed)
                if label == "demo" or method == "surgeon":
                    orig = next(
                        r
                        for r in earlier["rows"]
                        if r["schedule"] == task
                        and r["method"] == method
                        and r["width"] == 256
                        and r["variant"] == "published"
                    )
                    check(np.max(np.abs(memory.v)) == orig["max_value"], b, h, method)
                for shifted in (False, True):
                    bias = match_total(memory.b, len(source.k)) if shifted else memory.b
                    name = f"{method}_bf_{task}_{label}" + ("_shift" if shifted else "")
                    packed = pack(Memory(memory.k, bias, memory.v))
                    data.update({name + "_" + tag: x for tag, x in packed.items()})
                    decoded = unpack(packed)
                    audit.append(
                        dict(
                            book=b,
                            head=h,
                            method=method,
                            schedule=task,
                            record=name,
                            max_value=float(np.max(abs(memory.v))),
                            max_stored=float(np.max(abs(decoded.v))),
                            log_zero=float(
                                np.log(np.exp(decoded.b.astype("d")).sum() / len(source.k))
                            ),
                            fit_seconds=clock() - at if shifted else 0.0,
                            support_seconds=selected - begin if j == 0 and not shifted else 0.0,
                            scan_seconds=scanned - started
                            if method == SELECTORS[0] and j == 0 and not shifted
                            else 0.0,
                        )
                    )
    check(len(audit) == 12 and len(data) == 36)
    info = dict(
        book=b,
        head=h,
        baseline=earlier["stamp"],
        stamp=key(data),
        audit=audit,
        seconds=clock() - t0,
    )
    return info, data


def locations(b, h):
    return [WORK / f"bf_{b}_{h:02d}.{ext}" for ext in ("json", "npz")]


def stored(b, h, expected):
    meta, path = locations(b, h)
    info = json.loads(meta.read_text())
    check(info["book"] == b and info["head"] == h and info["baseline"] == expected)
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    check(
        key(data) == info["stamp"]
        and len(data) == 36
        and sum(a.nbytes for a in data.values()) == 12 * 33280
    )
    out = {}
    for row in info["audit"]:
        name = row["record"]
        out[name] = unpack({c: data[name + "_" + c] for c in "kbv"})
    check(len(out) == 12)
    return info, out


def fit(b, h, mode):
    meta, path = locations(b, h)
    if mode == "verify" or not meta.exists():
        info, data = encode(b, h)
        if not meta.exists():
            check(mode != "verify")
            tmp = path.with_suffix(".pending")
            with tmp.open("wb") as file:
                np.savez_compressed(file, **data)
            tmp.replace(path)
            tmp.write_text(json.dumps(info, allow_nan=False))
            tmp.replace(meta)
        old, _ = stored(b, h, info["baseline"])
        check(old["stamp"] == info["stamp"])
        for x, y in zip(old["audit"], info["audit"], strict=True):
            check(all(x[k] == v for k, v in y.items() if not k.endswith("seconds")))
    original_info, _ = ready(b, h)
    old, _ = stored(b, h, original_info["stamp"])
    print(mode, b, h, round(old["seconds"], 2), old["stamp"][:12], flush=True)
    return [dict(**r, sha=old["stamp"]) for r in old["audit"]]


def run(mode):
    check(mode in ("pilot", "export", "verify"))
    torch.set_num_threads(1)
    check_seals(
        "MATCHING-PLAN", "MATCHING-CORE", "MATCHING-STORAGE-PLAN", "MATCHING-BF", "RAYS-INPUTS"
    )
    verify()
    verify_sources()
    rows = []
    for b in VOLUMES:
        for h in range(HEADS):
            rows.extend(fit(b, h, mode))
            if mode == "pilot":
                return
    check(len(rows) == 576)
    save("storage", rows, mode)


if __name__ == "__main__":
    run(sys.argv[1])
