"""Regenerate the missing feature channels in the original encoder's environment."""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rays_encode import pad, windows


def questions(enc, old, destination, title):
    with (old / "data" / "questions.tsv").open() as stream:
        texts = [
            r["question"] for r in csv.DictReader(stream, delimiter="\t") if r["book"] == title
        ]
    _, rows = enc.features(texts, True)
    ids = enc.tok(texts, add_special_tokens=False)["input_ids"]
    ptr = np.r_[0, np.cumsum([len(x) for x in ids])]
    with np.load(destination.parent / "tangent" / f"{title}-probes.npz") as f:
        np.testing.assert_array_equal(ptr, f["ptr"])
        for k in ("q", "hidden"):
            np.testing.assert_array_equal(rows[k], f[k])
    np.testing.assert_array_equal(rows["ids"], np.concatenate(ids))
    np.savez(
        destination / f"{title}-ask.npz",
        ptr=ptr,
        **{k: rows[k] for k in ("q", "k", "v", "hidden", "ids")},
    )


@torch.inference_mode()
def convert(enc, destination, book):
    source = destination.parent / "hop" / "volumes" / f"source-{book}.json"
    obj = json.loads(source.read_bytes())
    tok = enc.tok
    rays = destination.parent / "rays"
    for split in ("docs", "questions"):
        start = time.perf_counter()
        passages = split == "docs"
        groups = tok(obj[split], add_special_tokens=False, verbose=False)["input_ids"]
        chunks, ptr = windows(groups, 96 if passages else 254)
        if not passages and len(groups) != len(chunks):
            raise ValueError("Overlong question")
        size = int(ptr[-1])
        ids = np.concatenate(groups)
        if ids.max() > np.iinfo(np.uint16).max or ids.min() < 0:
            raise ValueError("Unexpected token range")
        result = dict(ids=ids.astype(np.uint16))
        compare = {}
        if passages:
            for tag in ("q", "hidden"):
                result[tag] = np.lib.format.open_memmap(
                    destination / f"{book}-{tag}.stage.npy",
                    mode="w+",
                    dtype=np.float16,
                    shape=(size, 384),
                )
            for tag in ("k", "v"):
                compare[tag] = np.load(rays / f"{book}-{tag}.npy", mmap_mode="r")
        else:
            result.update({k: np.empty((size, 384), np.float16) for k in ("q", "k", "v", "hidden")})
        at = 0
        for j in range(0, len(chunks), 32):
            rows = chunks[j : j + 32]
            inp, mask, valid = pad(rows, tok.cls_token_id, tok.sep_token_id, tok.pad_token_id)
            value = enc.model(input_ids=inp, attention_mask=mask, output_hidden_states=True)
            z = value.hidden_states[-2]
            length = int(valid.sum())
            sl = slice(at, at + length)
            result["hidden"][sl] = value.last_hidden_state[valid].numpy()
            for tag in ("q", "k", "v"):
                layer = {"k": enc.layer.key, "v": enc.layer.value, "q": enc.layer.query}[tag]
                x = layer(z)[valid].numpy().astype(np.float16)
                if tag in compare:
                    np.testing.assert_array_equal(x, compare[tag][sl])
                else:
                    result[tag][sl] = x
            at += length
        if at != size or any(not np.isfinite(x).all() for x in result.values()):
            raise ValueError("Corrupt export")
        means = np.add.reduceat(result["hidden"], ptr[:-1], axis=0, dtype=np.float64)
        means /= np.diff(ptr)[:, None]
        leaf = "means" if passages else "queries"
        with np.load(rays / f"{book}-{leaf}.npz") as f:
            np.testing.assert_array_equal(f["ptr"], ptr)
            np.testing.assert_array_equal(f["paragraphs" if passages else "hidden"], means)
            if not passages:
                np.testing.assert_array_equal(f["q"], result["q"])
        if passages:
            for k in ("q", "hidden"):
                result[k].flush()
                (destination / f"{book}-{k}.stage.npy").replace(destination / f"{book}-{k}.npy")
            np.save(destination / f"{book}-ids.npy", result["ids"])
        else:
            np.savez(destination / f"{book}-ask.npz", ptr=ptr, **result)
        print(book, split, len(ptr) - 1, size, round(time.perf_counter() - start, 3), flush=True)
        del result, compare


def main():
    old, destination = (Path(p) for p in sys.argv[1:3])
    destination.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(old))
    from src.encoder import Encoder

    torch.set_num_threads(1)
    enc = Encoder()
    np.testing.assert_array_equal(enc.vocab, np.load(old / "tmp" / "vocab.npy"))
    for title in sys.argv[3:]:
        if title in ("alice", "oz"):
            questions(enc, old, destination, title)
        else:
            convert(enc, destination, int(title))


if __name__ == "__main__":
    main()
