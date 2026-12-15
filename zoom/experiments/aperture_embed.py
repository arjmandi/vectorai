"""Independent token states at the BGE ninth layer, including the original CLS retrieval vector."""

import argparse
import csv
import json
import time

import numpy as np
import torch

from .literary_bert import CACHE, PREFIX, RESULTS, Encoder


@torch.inference_mode()
def encode(net, text, side, layer=9, batch=64):
    t = net.tokenizer
    t.no_padding()
    t.enable_truncation(max_length=384)
    prefix = PREFIX if side == "query" else ""
    first = 1 if not prefix else len(t.encode(prefix).ids) - 1
    items = t.encode_batch([prefix + s for s in text])
    lengths = np.array([len(row.ids) for row in items])
    offsets = np.r_[0, np.cumsum(lengths - first - 1)]
    assert np.diff(offsets).min() > 0
    hid = np.empty((offsets[-1], 384), "f2")
    pooled = np.empty((len(lengths), 384), "f2")
    cls = np.empty_like(pooled)
    tokens = np.empty(offsets[-1], "i")
    slots = np.empty((offsets[-1], 2), "i")
    ix = np.argsort(lengths, kind="stable")
    for a in range(0, len(ix), batch):
        take = ix[a : a + batch]
        raw = np.zeros((len(take), lengths[take[-1]]), np.int64)
        for k, r in enumerate(take):
            raw[k, : lengths[r]] = items[r].ids
        x = torch.from_numpy(raw)
        output = net.model(input_ids=x, attention_mask=(x != 0).long(), output_hidden_states=True)
        layer_values = output.hidden_states[layer].numpy()
        cls[take] = layer_values[:, 0, :]
        pooled[take] = torch.nn.functional.normalize(output.last_hidden_state[:, 0], dim=-1).numpy()
        for k, r in enumerate(take):
            section = slice(offsets[r], offsets[r + 1])
            keep = slice(first, lengths[r] - 1)
            hid[section] = layer_values[k, keep]
            tokens[section] = raw[k, keep]
            slots[section] = np.asarray(items[r].offsets[keep]) - len(prefix)
    assert np.isfinite(hid).all() and (slots >= 0).all()
    return dict(ptr=offsets, x=hid, pooled=pooled, cls=cls, ids=tokens, slots=slots)


def run(model, names):
    root = CACHE / "aperture"
    records = []
    for name in names:
        data = json.loads((root / f"{name}.json").read_bytes())
        for part in ["doc", "query"]:
            path = root / f"{name}_{part}.npz"
            if not path.exists():
                t0 = time.perf_counter()
                saved = encode(model, data[part], part)
                elapsed = time.perf_counter() - t0
                temp = path.with_suffix(".temporary.npz")
                np.savez(temp, seconds=elapsed, **saved)
                temp.replace(path)
                del saved
            with np.load(path) as a:
                records.append(
                    dict(
                        name=name,
                        part=part,
                        rows=len(data[part]),
                        tokens=int(a["ptr"][-1]),
                        bytes=path.stat().st_size,
                        seconds=float(a["seconds"]),
                    )
                )
                print(records[-1], flush=True)
            with (
                RESULTS
                / ("aperture_cache_adv.csv" if list(names) == ["adv"] else "aperture_cache.csv")
            ).open("w", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=records[0].keys())
                w.writeheader()
                w.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    run(Encoder(), a.names)
