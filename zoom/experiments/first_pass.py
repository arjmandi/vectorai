"""Use a single position of the released decoder, with the original input and prefix."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.removal import assign, quantize, remove

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
BOOK = CACHE / "accounts"
BASE = BOOK / "first"
R = ROOT / "results"
D = 128
BLOCK = 64
NHEAD = {"short": 192, "tiny": 256}
SPLITS = {"train": 3177, "dev": 454, "test": 908}


def requests(part):
    values = json.loads((BOOK / "phrases" / f"{part}.json").read_bytes())
    # No target, id, label availability or metadata is passed to the generator or the extractor.
    body = [
        json.loads(line, parse_constant=lambda _: None)["summary/long"]
        for line in (CACHE / f"lexsum-{part}.json").read_bytes().splitlines()
        if line.strip()
    ]
    if len(body) != SPLITS[part] or len(values) != len(body):
        raise ValueError("Check input version")
    assert all(x.split() == d["terms"] for x, d in zip(body, values, strict=True))
    return body


def path(model, part, index):
    return BASE / f"{model}-{part}-{index}.npz"


class Start:
    def __init__(self, kind):
        from tokenizers import Tokenizer
        from transformers import AutoModelForSeq2SeqLM

        t0 = time.perf_counter()
        folder = BOOK / kind
        net = AutoModelForSeq2SeqLM.from_pretrained(
            folder, local_files_only=True, weights_only=True
        ).eval()
        self.body = net.model
        self.kind = kind
        self.prefix = getattr(net.config, "prefix", None) or ""
        self.start = int(net.generation_config.decoder_start_token_id)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(1024)
        self.features = {}
        self.heads = net.config.decoder_attention_heads
        self.project = (
            torch.randn(net.config.d_model, D, generator=torch.Generator().manual_seed(7515))
            / net.config.d_model**0.5
        )
        self.hooks = []
        for i, layer in enumerate(self.body.decoder.layers):
            att = layer.encoder_attn
            for key in ("q", "k", "v"):
                self.hooks.append(
                    getattr(att, key + "_proj").register_forward_hook(self.save((i, key)))
                )
            self.hooks.append(att.out_proj.register_forward_pre_hook(self.check(i)))
        self.ready = time.perf_counter() - t0
        print("loaded", kind, self.start, self.ready, flush=True)

    def save(self, key):
        def collect(_module, _args, output):
            self.features[key] = output[0].reshape(len(output[0]), self.heads, -1).transpose(0, 1)

        return collect

    def check(self, i):
        def remember(_module, inputs):
            self.features[i, "out"] = inputs[0].reshape(self.heads, -1)

        return remember

    def close(self):
        for h in self.hooks:
            h.remove()
        self.features.clear()

    @torch.inference_mode()
    def __call__(self, text, audit=False):
        self.features.clear()
        start = time.perf_counter()
        t = self.tokenizer.encode(self.prefix + text)
        indices, n = assign(text, t.offsets, len(self.prefix))
        owner = torch.from_numpy(indices)
        m = len(t.ids)
        # Exclude an invisible suffix from storage, but keep the original word count.
        known = int(indices.max() + 1)
        assert 0 < known <= n
        token = torch.tensor([t.ids], dtype=torch.long)
        split = time.perf_counter()
        states = self.body.encoder(
            input_ids=token, attention_mask=torch.ones_like(token), return_dict=True
        ).last_hidden_state
        first = time.perf_counter()
        decoded = self.body.decoder(
            input_ids=torch.tensor([[self.start]], dtype=torch.long),
            encoder_hidden_states=states,
            encoder_attention_mask=torch.ones_like(token),
            use_cache=False,
            return_dict=True,
        )
        assert decoded.last_hidden_state.shape == (1, 1, 1024)
        second = time.perf_counter()
        pos = torch.where(owner == -1, known, owner)
        count = torch.bincount(pos, minlength=known + 1)[:known]
        x = torch.zeros((known + 1, D))
        x.index_add_(0, pos, states[0] @ self.project)
        representation = x[:known] / count[:, None].clamp(min=1)
        seen = count > 0
        blocks = []
        audit_error = err = 0.0
        special = []
        retries = pairs = 0
        for i, layer in enumerate(self.body.decoder.layers):
            q, k, v, o = (self.features[i, f] for f in ("q", "k", "v", "out"))
            logits = (q @ k.transpose(1, 2))[:, 0] * layer.encoder_attn.scaling
            report = remove(logits, v, owner, known)
            err = max(err, float((report.head - o).abs().max()))
            retries += report.retries
            special.append(float(1 - report.probability.sum(0).mean()))
            if audit:
                peak = report.probability.argmax(0)
                for head, site in enumerate(peak.tolist()):
                    stay = owner != site
                    manual = (
                        torch.softmax(logits[head, stay].double(), dim=0) @ v[head, stay].double()
                    )
                    diff = float(torch.linalg.vector_norm(manual - o[head].double()))
                    audit_error = max(audit_error, abs(diff - float(report.movement[site, head])))
                    pairs += 1
            blocks.append([report.probability, report.movement])
        # Numbered heads stay distinct. No information about output targets or their lengths.
        attention, motion = [torch.cat(items, dim=1) for items in zip(*blocks, strict=True)]
        assert attention.shape == (known, NHEAD[self.kind])
        features = torch.cat(
            [
                seen[:, None].float(),
                torch.log1p(count[:, None]),
                representation,
                torch.log1p(m * attention),
                torch.log1p(m * motion),
            ],
            dim=1,
        ).numpy()
        features[~seen.numpy()] = 0
        self.features.clear()
        end = time.perf_counter()
        row = dict(
            model=self.kind,
            words=n,
            tokens=m,
            seen=int(seen.sum()),
            kept=known,
            unlinked=int((owner < 0).sum()),
            limit=int(m == 1024),
            outside=float(np.mean(special)),
            head_err=err,
            delete_err=audit_error,
            verify=pairs,
            unstable=retries,
            parse=split - start,
            encoder=first - split,
            first=second - first,
            field=end - second,
            all=end - start,
        )
        return features, row


def log(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(model, part, smoke=0):
    data = requests(part)
    folder = BASE
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    n_done = 0
    before = time.perf_counter()
    for j in range(0, len(data) if not smoke else smoke, BLOCK):
        file = path(model.kind, part, j)
        if file.exists() and not smoke:
            with np.load(file) as s:
                rows = json.loads(str(s["timing"]))
                assert len(rows) == min(BLOCK, len(data) - j)
                records.extend(rows)
            continue
        chunks = []
        segment = []
        for i, text in enumerate(data[j : j + (BLOCK if not smoke else min(BLOCK, smoke - j))], j):
            tensor, row = model(text, audit=i < 4)
            segment.append(dict(part=part, index=i, **row))
            chunks.append(tensor)
            n_done += 1
        values, radii = [], []
        for r, flat in zip(segment, chunks, strict=True):
            tick = time.perf_counter()
            code, scale = quantize(flat)
            values.append(code)
            radii.append(scale)
            r.update(compress=time.perf_counter() - tick)
            residual = abs(code * scale - flat)
            assert np.all(residual.max(0) <= 0.5001 * scale + 1e-6)
            r.update(worst=float(residual.max()), mean=float(residual.mean()), init=model.ready)
        code, scale = np.concatenate(values), np.stack(radii)
        ptr = np.r_[0, np.cumsum(list(map(len, chunks)))]
        if not smoke:
            with file.with_suffix(".part").open("wb") as stream:
                np.savez(stream, code=code, scale=scale, ptr=ptr, timing=json.dumps(segment))
            file.with_suffix(".part").replace(file)
        records.extend(segment)
        print(
            model.kind,
            part,
            j,
            len(segment),
            round(time.perf_counter() - before, 2),
            n_done,
            round(np.mean([r["all"] for r in segment]), 4),
            max(r["head_err"] for r in segment),
            flush=True,
        )
        if smoke:
            print(segment[0], flush=True)
    if not smoke:
        assert len(records) == len(data)
        log(R / f"first_{model.kind}_{part}.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=tuple(NHEAD))
    p.add_argument("splits", nargs="+", choices=tuple(SPLITS))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--smoke", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = Start(args.model)
    try:
        for part in args.splits:
            run(model, part, args.smoke)
    finally:
        model.close()
