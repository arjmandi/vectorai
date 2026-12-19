"""Independent FP32 verifier with literal masks. The reference checks keep all queries and keys."""

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as f

from src.data import CACHE


def take(x, location):
    return x.gather(1, location[:, :, None].expand(-1, -1, x.shape[-1]))


def heads(x):
    return x.reshape(*x.shape[:2], 12, 32).transpose(1, 2)


def flatten(x):
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], 384)


def movement(q, k, v, mask, keep, valid):
    """Audit the deletion flow with all retained query rows. Matrix size matters here."""
    score = (q.double() @ k.transpose(2, 3).double()) * 32 ** (-0.5)
    score.masked_fill_(~mask[:, None, None, :], float("-inf"))
    ids = torch.arange(k.shape[2])[None, None, :]
    kept = ((ids == keep[:, :, None]) & valid[:, :, None]).any(1)
    if not torch.all(kept <= mask):
        raise ArithmeticError("An inactive position was selected")
    dropped = mask & ~kept

    # Keep both conditional means stable even on nearly empty heads.
    def conditional(active):
        raw = score.masked_fill(~active[:, None, None, :], float("-inf"))
        return raw.softmax(-1).nan_to_num() @ v.double()

    prob = score.softmax(-1)
    mass = (prob * dropped[:, None, None, :]).sum(-1)
    prior = prob @ v.double()
    subset = conditional(kept)
    deviation = conditional(dropped) - subset
    estimated = prior - mass[..., None] * deviation
    distance = (subset - prior).norm(dim=-1)
    times = torch.tensor([0.01, 0.5, 2.0, 5.0, 12.0], dtype=torch.float64)
    peak = 0.0
    for t in times:
        a = mass * torch.exp(-t)
        y = subset + (a / (1 - mass + a))[..., None] * deviation
        direct = (score - t * dropped[:, None, None, :]).softmax(-1) @ v.double()
        peak = max(peak, float((direct - y).abs().max()))
    used = valid[:, None, :].expand_as(mass)
    return dict(
        flow_max=peak,
        end_max=float((estimated - subset).abs().max()),
        heads=int(used.sum()),
        mass=float(mass[used].mean()),
        peak=float(mass[used].max()),
        moved=float(distance[used].mean()),
        furthest=float(distance[used].max()),
    )


class Reference:
    def __init__(self):
        raw = load_file(CACHE / "reader" / "model.safetensors")
        self.w = {k.removeprefix("bert."): v for k, v in raw.items()}
        for i in range(12):
            p = f"encoder.layer.{i}.attention.self."
            for ext in (".bias", ".weight"):
                self.w[p + "qkv" + ext] = torch.cat(
                    [self.w.pop(p + t + ext) for t in ("query", "key", "value")]
                )

    def norm(self, x, name):
        return f.layer_norm(x, (384,), self.w[name + ".weight"], self.w[name + ".bias"], 1e-12)

    def linear(self, x, name):
        return f.linear(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def finish(self, x, u, p):
        y = self.linear(flatten(u), p + "attention.output.dense")
        x = self.norm(x + y, p + "attention.output.LayerNorm")
        z = self.linear(f.gelu(self.linear(x, p + "intermediate.dense")), p + "output.dense")
        return self.norm(x + z, p + "output.LayerNorm")

    @torch.inference_mode()
    def __call__(self, layout, bridge, checks=None):
        ids, ty = torch.from_numpy(layout.ids), torch.from_numpy(layout.types)
        pos = self.w["embeddings.position_embeddings.weight"][: ids.shape[1]]
        x = self.norm(
            (
                self.w["embeddings.word_embeddings.weight"][ids]
                + self.w["embeddings.token_type_embeddings.weight"][ty]
            )
            + pos,
            "embeddings.LayerNorm",
        )
        mask = ids != 0
        for t in range(12):
            p = f"encoder.layer.{t}."
            cut = t in layout.cuts
            if cut:
                keep, valid = layout.cuts[t]
                keep = torch.from_numpy(keep).long()
                valid = torch.from_numpy(valid)
                if not bridge:
                    x = take(x, keep)
                    mask = valid
            q, k, v = self.linear(x, p + "attention.self.qkv").chunk(3, -1)
            if cut and bridge:
                if checks is not None:
                    all_q = f.scaled_dot_product_attention(
                        heads(q), heads(k), heads(v), mask[:, None, None, :]
                    )
                    expected = take(self.finish(x, all_q, p), keep)
                q = take(q, keep)
                x = take(x, keep)
            u = f.scaled_dot_product_attention(heads(q), heads(k), heads(v), mask[:, None, None, :])
            x = self.finish(x, u, p)
            if cut and bridge:
                if checks is not None:
                    row = movement(heads(q), heads(k), heads(v), mask, keep, valid)
                    delta = (expected - x)[valid].abs()
                    checks.append(
                        dict(
                            layer=t, cut_max=float(delta.max()), cut_mean=float(delta.mean()), **row
                        )
                    )
                mask = valid
        return self.linear(x, "qa_outputs").numpy()


def compare(loaded, layout, output):
    y = loaded(
        input_ids=torch.from_numpy(layout.ids).long(),
        token_type_ids=torch.from_numpy(layout.types).long(),
        attention_mask=torch.from_numpy(layout.ids != 0).long(),
    )
    z = torch.stack([y.start_logits, y.end_logits], dim=-1).detach().numpy()
    return float(np.max(np.abs(z - output)))
