"""Cross-statement MiniLM. No story boundaries, source metadata or query inputs."""

import json
import resource
from time import perf_counter as clock

import numpy as np
from window_data import ROOT, index, key, material, split_receipt

from common import MINILM, digest, save_array, save_json, verify

WINDOW = 12
CACHE = ROOT / "tmp" / "window"
MODEL = ROOT / "window-teacher.json"
SPLIT = ROOT / "window-split.json"
D = 1536


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(2)
        hashes = {
            k: v["sha256"]
            for k, v in json.loads(open("results/shared.json").read())["encoder_files"].items()
        }
        for name, sha in hashes.items():
            verify(MINILM / name, sha)
        self.tok = AutoTokenizer.from_pretrained(MINILM, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            MINILM, local_files_only=True, use_safetensors=True, attn_implementation="eager"
        ).eval()
        self.hashes = hashes

    def __call__(self, lines, progress=False):
        import torch

        start = clock()
        ids = self.tok(list(lines), add_special_tokens=False)["input_ids"]
        dot = self.tok.convert_tokens_to_ids(".")
        assert all(row[-1] == dot and len(row) > 2 for row in ids)
        batch = 32
        blocks = WINDOW * batch
        output = np.empty((len(lines), D), np.float32)
        with torch.inference_mode():
            for begin in range(0, len(ids), blocks):
                part = ids[begin : begin + blocks]
                chunk = []
                coords = []
                for b in range(0, len(part), WINDOW):
                    doc = [self.tok.cls_token_id]
                    for row in part[b : b + WINDOW]:
                        coords.append((len(chunk), len(doc), len(doc) + len(row) - 2))
                        doc.extend(row)
                    chunk.append(doc + [self.tok.sep_token_id])
                n = max(map(len, chunk))
                assert n <= 256
                code = torch.tensor(
                    [doc + [self.tok.pad_token_id] * (n - len(doc)) for doc in chunk]
                )
                state = self.model(
                    input_ids=code, attention_mask=(code != self.tok.pad_token_id).long()
                ).last_hidden_state
                i, a, z = torch.tensor(coords).T
                # Fixed four pools per statement with no terminal dot.
                span = z - a + 1
                col = torch.arange(int(span.max()))
                states = state[i[:, None], (a[:, None] + col).clamp(max=n - 1)]
                mean = (states * (col < span[:, None])[:, :, None]).sum(1) / span[:, None]
                y = torch.cat((state[i, a], state[i, a + 1], state[i, z], mean), dim=1)
                output[begin : begin + len(part)] = y.numpy()
                if progress and begin % (blocks * 10) == 0:
                    print(
                        "encoded",
                        begin + len(part),
                        len(lines),
                        round(clock() - start, 1),
                        flush=True,
                    )
        assert np.isfinite(output).all()
        return output


def load(split_id, version="original"):
    assert split_id in ("train", "dev")
    meta = json.loads(MODEL.read_text())["sets"][f"{split_id}-{version}"]
    p = CACHE / f"{split_id}-{version}.npy"
    x = np.load(verify(p, meta["sha256"]), mmap_mode="r")
    return x, meta


def calibration():
    data = index()
    receipt = split_receipt(data)
    if SPLIT.exists():
        assert receipt == json.loads(SPLIT.read_text())
    else:
        save_json(SPLIT, receipt)
    encoder = Encoder()
    info = dict(width=WINDOW, encoder=encoder.hashes, split=digest(SPLIT), sets={})
    for subset, v in [("train", "original"), ("dev", "original"), ("dev", "edited")]:
        lines, off, q, pairs = material(data, subset, v)
        name = str(subset) + "-" + v
        print(name, off, len(q), len(pairs), flush=True)
        dest = CACHE / f"{name}.npy"
        if dest.exists():
            _, saved = load(subset, v)
            assert saved["source"] == key(lines)
            info["sets"][name] = saved
        else:
            t = clock()
            x = encoder(lines, progress=True)
            sec = clock() - t
            save_array(dest, x)
            info["sets"][name] = dict(
                rows=len(x),
                offsets=off,
                source=key(lines),
                sha256=digest(dest),
                size=dest.stat().st_size,
                seconds=sec,
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            save_json(MODEL, info)
    save_json(MODEL, info)


if __name__ == "__main__":
    calibration()
