"""Recover the exact integer origin of each retained token without exposing source text."""

import csv
import json
import sys
import time

import numpy as np
import torch

from src.data import RESULTS
from src.edge_data import digest
from src.vertex_data import FOLDER, ptr, text, titles

from .vertices_encode import encoder


def tokens(model, strings):
    feat = model.preprocess(strings, prompt=model.prompts["document"], task="document")
    data = model[2](feat, task="document")
    ids = data["input_ids"]
    mask = data["attention_mask"].bool()
    if ids.min() < 0 or ids.max() >= 30522 or len(ids) != len(strings):
        raise ValueError("Check WordPiece table")
    return ids[mask].numpy().astype("<u2"), mask.sum(1).numpy()


@torch.inference_mode()
def main(split):
    torch.set_num_threads(1)
    net = encoder()
    rows = []
    for b in titles(split):
        t = time.perf_counter()
        x = json.loads(text(b).read_bytes())["docs"]
        p = ptr(b)
        check = net.encode_document(x[:3], batch_size=3, output_value=None, show_progress_bar=False)
        valid = np.concatenate([a["input_ids"][a["attention_mask"].bool()].numpy() for a in check])
        pieces = []
        for j in range(0, len(x), 192):
            ids, length = tokens(net, x[j : j + 192])
            np.testing.assert_array_equal(length, np.diff(p[j : j + len(length) + 1]))
            pieces.append(ids)
        flat = np.concatenate(pieces)
        np.testing.assert_array_equal(flat[: p[3]], valid)
        if len(flat) != p[-1]:
            raise ValueError("Different tokenization")
        distinct = np.unique(flat)
        word_file = FOLDER / f"ids-{b}.npy"
        np.save(word_file, flat, allow_pickle=False)
        elapsed = time.perf_counter() - t
        rows.append(
            dict(
                book=b,
                n=len(p) - 1,
                positions=len(flat),
                types=len(distinct),
                checked=len(valid),
                seconds=elapsed,
                source=digest(text(b)),
                record=digest(word_file),
            )
        )
        print(b, len(flat), len(distinct), round(elapsed, 3), flush=True)
    with (RESULTS / f"vertices_{split}_codes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
