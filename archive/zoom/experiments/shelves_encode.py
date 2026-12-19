"""Use the first experiment's frozen encoder and character mapping one book at a time."""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rays_encode import pad, windows


def stamp(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(folder, b):
    return folder.parent / "hop" / "volumes" / f"source-{b}.json"


def groups(enc, folder, b, k):
    obj = json.loads(source(folder, b).read_bytes())
    pieces = enc.tok(obj[k], add_special_tokens=False, verbose=False)["input_ids"]
    chunks, ptr = windows(pieces, 96 if k == "docs" else 254)
    if k == "questions" and len(chunks) != len(pieces):
        raise ValueError(f"Oversize request in {b}")
    ids = np.concatenate(pieces)
    if ids.max() >= 65536 or ids.min() < 0:
        raise ValueError("Invalid source codes")
    return ids.astype("<u2"), ptr, chunks


def catalogue(enc, folder, results, titles):
    rows = []
    for b in titles:
        start = time.perf_counter()
        ids, ptr, chunks = groups(enc, folder, b, "docs")
        elapsed = time.perf_counter() - start
        dest = folder / f"codes-{b}.npz"
        np.savez(dest, ids=ids, ptr=ptr)
        rows.append(
            dict(
                book=b,
                positions=len(ids),
                passages=len(ptr) - 1,
                longest=int(np.diff(ptr).max()),
                chunks=len(chunks),
                seconds=elapsed,
                data=stamp(source(folder, b)),
                sha256=stamp(dest),
            )
        )
        print(b, len(ids), len(ptr) - 1, rows[-1]["longest"], round(elapsed, 3), flush=True)
    with (results / "shelves_codes.csv").open("w", newline="") as f:
        log = csv.DictWriter(f, fieldnames=rows[0].keys())
        log.writeheader()
        log.writerows(rows)


@torch.inference_mode()
def project(enc, folder, b, k, pilot=False):
    started = time.perf_counter()
    ids, ptr, chunks = groups(enc, folder, b, k)
    if k == "docs" and not pilot:
        with np.load(folder / f"codes-{b}.npz") as f:
            np.testing.assert_array_equal(f["ids"], ids)
            np.testing.assert_array_equal(f["ptr"], ptr)
    dest = folder / (f"v-{b}.npy" if k == "docs" else f"ask-{b}.npz")
    if k == "docs" and not pilot:
        stage = dest.with_suffix(".stage.npy")
        out = np.lib.format.open_memmap(stage, mode="w+", dtype="<f2", shape=(len(ids), 384))
    else:
        out = np.empty((len(ids), 384), dtype="<f2")
    n = 0
    tokens = 0
    for j in range(0, len(chunks), 32):
        arr, mask, valid = pad(
            chunks[j : j + 32], enc.tok.cls_token_id, enc.tok.sep_token_id, enc.tok.pad_token_id
        )
        res = enc.model(input_ids=arr, attention_mask=mask, output_hidden_states=True)
        chunk = enc.layer.value(res.hidden_states[-2])[valid].numpy()
        if not np.isfinite(chunk).all():
            raise ArithmeticError("Nonfinite projection")
        count = len(chunk)
        out[n : n + count] = chunk
        tokens += arr.numel()
        n += count
        if (j // 32 + 1) % 200 == 0:
            print(b, k, n, len(out), round(time.perf_counter() - started, 3), flush=True)
    if n != len(ids) or not np.isfinite(out).all():
        raise ValueError("Incomplete projection")
    if pilot:
        if k == "docs":
            np.testing.assert_array_equal(ids, np.load(folder.parent / "bearings" / f"{b}-ids.npy"))
            np.testing.assert_array_equal(
                out, np.load(folder.parent / "rays" / f"{b}-v.npy", mmap_mode="r")
            )
            with np.load(folder.parent / "rays" / f"{b}-means.npz") as f:
                np.testing.assert_array_equal(ptr, f["ptr"])
        else:
            with np.load(folder.parent / "bearings" / f"{b}-ask.npz") as f:
                for key, x in (("ptr", ptr), ("ids", ids), ("v", out)):
                    np.testing.assert_array_equal(x, f[key])
        check = hashlib.sha256(out).hexdigest()
    else:
        if k == "docs":
            out.flush()
            stage.replace(dest)
        else:
            np.savez(dest, ids=ids, ptr=ptr, v=out)
        check = stamp(dest)
    elapsed = time.perf_counter() - started
    result = dict(
        book=b,
        channel=k,
        n=len(ptr) - 1,
        positions=n,
        padded=tokens,
        chunks=len(chunks),
        source_bytes=out.nbytes,
        seconds=elapsed,
        sha256=check,
        source=stamp(source(folder, b)),
        pilot=int(pilot),
    )
    print("ok", b, k, n, round(elapsed, 3), flush=True)
    return result


def main():
    old, folder, results = map(Path, sys.argv[1:4])
    mode = sys.argv[4]
    folder.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(old))
    from src.encoder import Encoder

    torch.set_num_threads(1)
    enc = Encoder()
    np.testing.assert_array_equal(enc.vocab, np.load(old / "tmp" / "vocab.npy"))
    with (results / "volume_inventory.csv").open() as f:
        titles = [
            int(r["book"])
            for r in csv.DictReader(f)
            if r["split"] == "test" and int(r["book"]) not in (24, 27, 32, 41)
        ]
    if len(titles) != 16:
        raise ValueError("Changed roster")
    if mode == "catalogue":
        catalogue(enc, folder, results, titles)
    elif mode == "pilot":
        check = [project(enc, folder, 24, k, True) for k in ("docs", "questions")]
        with (results / "shelves_pilot.csv").open("w", newline="") as f:
            log = csv.DictWriter(f, fieldnames=check[0].keys())
            log.writeheader()
            log.writerows(check)
    elif mode in ("questions", "docs"):
        b = int(sys.argv[5])
        if b not in titles:
            raise ValueError("Wrong source")
        if mode == "questions" and not (folder / f"sealed-{b}.json").exists():
            raise ValueError("Freeze the writer before generating query inputs")
        result = project(enc, folder, b, mode)
        (folder / f"{mode}-{b}.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    else:
        raise ValueError("Unknown task")


if __name__ == "__main__":
    main()
