"""Measure two frozen attention queries over every shortlisted title and sentence."""

import argparse
import csv
import json
import time

import numpy as np
import torch

from src.removal import assign, quantize, remove

from .literary_bert import CACHE, RESULTS, Encoder

ROOT = CACHE / "ladder"
DEPTHS = (4, 8, 12)
D = 64
EXPECTED = 2 + D + 2 * len(DEPTHS) + 48 * len(DEPTHS)
BATCH = 36


def examples(tokenizer, rows, ptr, choice):
    pairs = []
    for row, i, j in zip(rows, ptr[:-1], ptr[1:], strict=True):
        assert "title" in row
        pairs.extend((row["title"], row["sentences"][k]) for k in choice[i:j])
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=192)
    result = []
    for (_heading, s), pair in zip(pairs, tokenizer.encode_batch(pairs), strict=True):
        group = np.asarray([k if k is not None else -1 for k in pair.sequence_ids])
        if not (group == 0).any() or not (group == 1).any():
            raise ValueError("Both title and sentence must have a token")
        address, n = assign(s, np.asarray(pair.offsets)[group == 1])
        owner = np.full(len(group), -1, dtype="i8")
        owner[group == 1] = address
        result.append((pair.ids, group == 0, owner, n))
    return result


class Reads:
    def __init__(self):
        self.encoder = Encoder()
        self.snapshots = {}
        self.handles = []
        for layer in DEPTHS:
            head = self.encoder.model.encoder.layer[layer - 1].attention.output.dense

            def observe(module, args, layer=layer):
                self.snapshots[layer] = args[0][:, 0].reshape(len(args[0]), 12, 32)

            self.handles.append(head.register_forward_pre_hook(observe))
        self.projection = torch.randn(384, D, generator=torch.Generator().manual_seed(778977)) / (
            384**0.5
        )

    @torch.inference_mode()
    def read(self, items):
        count = len(items)
        steps = max(len(ids) for ids, *_ in items)
        x = np.zeros((count, steps), dtype="i8")
        title = np.zeros_like(x)
        for i, (ids, head, _, _) in enumerate(items):
            x[i, : len(ids)] = ids
            title[i, : len(ids)] = head
        tokens = torch.from_numpy(x)
        weighted = torch.from_numpy(title).float()
        weighted /= weighted.sum(1, keepdim=True)
        self.snapshots.clear()
        output = self.encoder.model(
            input_ids=tokens, attention_mask=(tokens != 0).long(), output_hidden_states=True
        )
        hidden = output.hidden_states
        states = hidden[9] @ self.projection
        field = []
        for depth in DEPTHS:
            first = hidden[depth - 1]
            layer = self.encoder.model.encoder.layer[depth - 1].attention.self

            def heads(t, first=first):
                return t(first).reshape(count, steps, 12, 32).transpose(1, 2)

            query, key, value = map(heads, (layer.query, layer.key, layer.value))
            probes = torch.stack((query[:, :, 0], (query * weighted[:, None, :, None]).sum(2)), 2)
            logits = (probes @ key.transpose(-1, -2)) * (32**-0.5)
            after = torch.nn.functional.normalize(hidden[depth], dim=-1)
            summaries = torch.stack((after[:, 0], (after * weighted[:, :, None]).sum(1)), 1)
            similarities = after @ torch.nn.functional.normalize(summaries, dim=-1).transpose(1, 2)
            field.append((logits, value, similarities, self.snapshots[depth]))
        result = []
        diagnostics = []
        for i, (ids, _, owner, n) in enumerate(items):
            m = len(ids)
            valid = np.flatnonzero(owner >= 0)
            where = torch.from_numpy(owner)
            word = torch.from_numpy(owner[valid])
            size = torch.bincount(word, minlength=n).float().reshape(-1, 1)

            def pool(h, valid=valid, n=n, word=word, size=size):
                a = h.new_zeros((n, h.shape[-1]))
                a.index_add_(0, word, h[valid])
                return a / size.clamp(min=1)

            context = [(size > 0).float(), size, pool(states[i])]
            mass = []
            movement = []
            check = deletion = 0.0
            retry = 0
            for z, value, sim, exact in field:
                logits = z[i, :, :, :m].transpose(0, 1).reshape(24, m)
                values = value[i, :, :m].repeat(2, 1, 1)
                response = remove(logits, values, where, n)
                check = max(check, float((response.head[:12] - exact[i]).abs().max()))
                retry += response.retries
                # Verify the full removal of the highest mass word against independent
                # masked softmax calculations, for every head of each probe.
                omitted = response.probability.argmax(0)
                hit = where[None, :] == omitted[:, None]
                masked = logits.masked_fill(hit, -torch.inf)
                replacement = (masked.softmax(1)[:, None, :] @ values)[:, 0]
                direct = torch.linalg.vector_norm(replacement - response.head, dim=1)
                displacement = response.movement[omitted, torch.arange(24)]
                deletion = max(deletion, float((direct - displacement).abs().max()))
                context.append(pool(sim[i]))
                mass.append(torch.log1p(m * response.probability))
                movement.append(torch.log1p(m * response.movement))
            features = torch.cat([*context, *mass, *movement], dim=1).numpy()
            if (
                features.shape != (n, EXPECTED)
                or not np.isfinite(features).all()
                or check > 2.0e-4
                or deletion > 0.005
            ):
                raise ArithmeticError(f"Bad readout {features.shape} {check} {deletion}")
            result.append(features)
            diagnostics.append((m, n, int((size == 0).sum()), check, deletion, retry))
        return result, np.asarray(diagnostics)


def process(engine, part, k, docs):
    start = time.perf_counter()
    with np.load(ROOT / f"source-{part}-{k}.npz") as r:
        assert np.array_equal(r["ids"], [a["id"] for a in docs])
        ptr = r["ptr"]
        items = examples(engine.encoder.tokenizer, docs, r["sent"], r["choice"])
        assert np.array_equal(r["length"], [t[3] for t in items])
    prep = time.perf_counter()
    indices = np.argsort(np.asarray([len(t[0]) for t in items]), kind="stable")
    all_read = [None] * len(items)
    checks = []
    for first in range(0, len(indices), BATCH):
        take = indices[first : first + BATCH]
        x, z = engine.read([items[i] for i in take])
        checks.append(z)
        for j, y in zip(take, x, strict=True):
            all_read[j] = y
    end = time.perf_counter()
    raw = np.vstack(all_read)
    code = []
    scale = []
    errors = []
    for a, b in zip(ptr[:-1], ptr[1:], strict=True):
        q, s = quantize(raw[a:b])
        errors.append(float(np.max(abs(q * s - raw[a:b]))))
        code.append(q)
        scale.append(s)
    stats = np.concatenate(checks)
    file = ROOT / f"head-{part}-{k}.npz"
    tmp = file.with_suffix(".temporary.npz")
    np.savez(tmp, ptr=ptr, code=np.vstack(code), scale=np.stack(scale))
    tmp.replace(file)
    return dict(
        part=part,
        start=k,
        n=len(docs),
        pairs=len(items),
        words=int(ptr[-1]),
        tokens=int(stats[:, 0].sum()),
        full=int(np.sum(stats[:, 0] == 192)),
        unseen=int(stats[:, 2].sum()),
        head=stats[:, 3].max(),
        deletion=stats[:, 4].max(),
        guard=int(stats[:, 5].sum()),
        quantization=max(errors),
        prep=prep - start,
        field=end - prep,
        total=time.perf_counter() - start,
        bytes=file.stat().st_size,
    )


def run(phase):
    parts = {
        "pilot": ["article_rank1"],
        "fit": ["article_rank1", "article_rank2", "article_select1", "article_select2"],
        "audit": ["ladder_iclr", "ladder_neurips", "ladder_extra", "ladder_icml", "ladder_emnlp"],
    }[phase]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    engine = Reads()
    out = []
    t = time.perf_counter()
    for part in parts:
        rows = json.loads((CACHE / f"sci-{part}.json").read_bytes())
        for k in range(0, len(rows), 12):
            stats = process(engine, part, k, rows[k : k + 12])
            if phase == "pilot":
                print(stats, flush=True)
                return
            out.append(stats)
            if k % 60 == 0 or k + 12 >= len(rows):
                print(
                    part,
                    k,
                    stats["pairs"],
                    round(time.perf_counter() - t, 1),
                    stats["head"],
                    stats["deletion"],
                    flush=True,
                )
                with (RESULTS / f"ladder_field_{phase}.csv").open("w") as f:
                    writer = csv.DictWriter(f, fieldnames=out[0].keys())
                    writer.writeheader()
                    writer.writerows(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["pilot", "fit", "audit"])
    args = p.parse_args()
    run(args.phase)
