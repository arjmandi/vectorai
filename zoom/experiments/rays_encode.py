"""Run with the frozen bookfield interpreter. Read its encoder without writing to that study."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def windows(groups, width=96):
    sizes = np.array([len(row) for row in groups])
    if not len(sizes) or sizes.min() <= 0 or width < 1:
        raise ValueError("Empty text or window")
    pieces = [row[j : j + width] for row in groups for j in range(0, len(row), width)]
    return pieces, np.r_[0, np.cumsum(sizes)]


def pad(pieces, start, stop, pad_id):
    count = max(map(len, pieces)) + 2
    ids = torch.full((len(pieces), count), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(pieces):
        n = len(row)
        ids[i, : n + 2] = torch.tensor([start, *row, stop])
        valid[i, 1 : n + 1] = True
        mask[i, : n + 2] = 1
    return ids, mask, valid


@torch.inference_mode()
def convert(enc, book, src, out):
    obj = json.loads(src.read_bytes())
    tok = enc.tok
    meta = {"book": book}
    for topic in ("docs", "questions"):
        t0 = time.perf_counter()
        groups = tok(obj[topic], add_special_tokens=False, verbose=False)["input_ids"]
        chunks, ptr = windows(groups, 96 if topic == "docs" else 254)
        if topic == "questions" and len(chunks) != len(groups):
            raise ValueError("Overlong question")
        size = ptr[-1]
        hidden = np.empty((size, 384), np.float16)
        project = ("k", "v") if topic == "docs" else ("q",)
        arrays = {}
        for tag in project:
            arrays[tag] = (
                np.lib.format.open_memmap(
                    out / f"{book}-{tag}.stage.npy", mode="w+", dtype=np.float16, shape=hidden.shape
                )
                if topic == "docs"
                else np.empty_like(hidden)
            )
        at = 0
        for j in range(0, len(chunks), 32):
            rows = chunks[j : j + 32]
            ids, mask, valid = pad(rows, tok.cls_token_id, tok.sep_token_id, tok.pad_token_id)
            value = enc.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            z = value.hidden_states[-2]
            length = int(valid.sum())
            hidden[at : at + length] = value.last_hidden_state[valid].numpy()
            for tag in project:
                layer = {"k": enc.layer.key, "v": enc.layer.value, "q": enc.layer.query}[tag]
                arrays[tag][at : at + length] = layer(z)[valid].numpy()
            at += length
            if (j // 32 + 1) % 100 == 0:
                print(
                    book,
                    topic,
                    j + len(rows),
                    len(chunks),
                    at,
                    round(time.perf_counter() - t0, 3),
                    flush=True,
                )
        if at != size or any(not np.isfinite(x).all() for x in [hidden, *arrays.values()]):
            raise ValueError("Projection failed")
        means = np.add.reduceat(hidden, ptr[:-1], axis=0, dtype=np.float64) / np.diff(ptr)[:, None]
        if topic == "docs":
            for k, ar in arrays.items():
                ar.flush()
                (out / f"{book}-{k}.stage.npy").replace(out / f"{book}-{k}.npy")
            np.savez(
                out / f"{book}-means.npz",
                paragraphs=means,
                ptr=ptr,
                book=hidden.mean(0, dtype=float),
            )
        else:
            np.savez(out / f"{book}-queries.npz", q=arrays["q"], hidden=means, ptr=ptr)
        meta[topic] = len(groups)
        meta[topic + "_tokens"] = int(at)
        meta[topic + "_chunks"] = len(chunks)
        meta[topic + "_seconds"] = time.perf_counter() - t0
        del arrays, hidden
    print(meta, flush=True)
    (out / f"{book}-ready.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    old, inputs, out = (Path(p) for p in sys.argv[1:4])
    sys.path.insert(0, str(old))
    from src.encoder import Encoder

    torch.set_num_threads(1)
    enc = Encoder()
    for arg in sys.argv[4:]:
        convert(enc, int(arg), inputs / f"source-{arg}.json", out)


if __name__ == "__main__":
    main()
