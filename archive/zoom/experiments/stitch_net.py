"""Reference model for the delayed interaction reader, trained locally on CPU."""

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .aperture_head import CACHE, HOME

WEIGHTS = CACHE / "reader" / "model.safetensors"
FOLDER = HOME / "stitch"
H = 384
HEADS = 12
LAYERS = 12
MAIN = 9


def state():
    w = load_file(str(WEIGHTS))
    return {k.removeprefix("bert."): v.float() for k, v in w.items()}


def load_into(module, w, prefix):
    own = module.state_dict()
    module.load_state_dict({k: w[f"{prefix}.{k}"] for k in own})


class Block(nn.Module):
    def __init__(self, w, index, drop=0.1):
        super().__init__()
        prefix = f"encoder.layer.{index}"
        self.qkv = nn.Linear(H, H * 3)
        self.dense = nn.Linear(H, H)
        self.norm = nn.LayerNorm(H, eps=1.0e-12)
        self.up = nn.Linear(H, H * 4)
        self.down = nn.Linear(H * 4, H)
        self.ln = nn.LayerNorm(H, eps=1.0e-12)
        self.drop = nn.Dropout(drop)
        if w is not None:
            self.qkv.load_state_dict(
                {
                    field: torch.cat(
                        [
                            w[f"{prefix}.attention.self.{k}.{field}"]
                            for k in ("query", "key", "value")
                        ]
                    )
                    for field in ("weight", "bias")
                }
            )
            for part, label in [
                (self.dense, "attention.output.dense"),
                (self.norm, "attention.output.LayerNorm"),
                (self.up, "intermediate.dense"),
                (self.down, "output.dense"),
                (self.ln, "output.LayerNorm"),
            ]:
                load_into(part, w, prefix + "." + label)

    def forward(self, x, mask):
        b, t, _ = x.shape
        # The attention itself is deterministic. Dropout applies after each output map.
        q, k, v = self.qkv(x).reshape(b, t, 3, HEADS, H // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        a = self.norm(x + self.drop(self.dense(mixed.transpose(1, 2).reshape(b, t, H))))
        return self.ln(a + self.drop(self.down(F.gelu(self.up(a)))))


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        w = state()
        self.blocks = nn.ModuleList(Block(w, j) for j in range(LAYERS))
        self.word = nn.Embedding.from_pretrained(w["embeddings.word_embeddings.weight"])
        self.position = nn.Embedding.from_pretrained(w["embeddings.position_embeddings.weight"])
        self.side = nn.Embedding.from_pretrained(w["embeddings.token_type_embeddings.weight"])
        self.norm = nn.LayerNorm(H, eps=1.0e-12)
        load_into(self.norm, w, "embeddings.LayerNorm")
        self.response = nn.Linear(H, 2)
        load_into(self.response, w, "qa_outputs")
        self.eval()

    def forward(self, ids, side, keep, stop=None):
        positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
        x = self.norm(self.word(ids) + self.position(positions) + self.side(side))
        data = {}
        for i, block in enumerate(self.blocks, 1):
            x = block(x, ids != 0)
            if i in keep:
                data[i] = x
            if i == stop:
                return data, None
        return data, self.response(x)


class Reader(nn.Module):
    def __init__(self, cut=MAIN, initialize=True):
        super().__init__()
        if not 0 <= cut < LAYERS:
            raise ValueError("Check number of shared layers")
        self.cut = cut
        w = state() if initialize else None
        self.question = nn.Linear(H, H)
        self.document = nn.Linear(H, H)
        self.null = nn.Linear(H, H)
        self.sep = nn.Parameter(torch.zeros(2, H))
        self.blocks = nn.ModuleList(Block(w, j) for j in range(cut, LAYERS))
        self.response = nn.Linear(H, 2)
        if w is not None:
            load_into(self.response, w, "qa_outputs")
        with torch.no_grad():
            for side in (self.question, self.document, self.null):
                side.weight.copy_(torch.eye(H))
                side.bias.zero_()

    def seed(self, data):
        with torch.no_grad():
            for name in ("document", "question", "null"):
                matrix = torch.as_tensor(data[f"{self.cut}.{name}"], dtype=torch.float32)
                getattr(self, name).weight.copy_(matrix[:-1].T)
                getattr(self, name).bias.copy_(matrix[-1])
            self.sep.copy_(torch.as_tensor(data[f"{self.cut}.sep"]))

    def forward(self, q, qok, d, dok, ref, bits=0):
        b = len(d)
        q = self.question(q)
        d = self.document(d)
        if bits == 8:
            scale = d.detach().abs().amax(-1, keepdim=True).clamp(min=1e-5) / 127.0
            d = d + ((d / scale).round() * scale - d).detach()
        elif bits != 0:
            raise ValueError("Only 8-bit or full states")
        null = self.null(ref)
        # Blocks after the positional embedding are permutation equivariant.
        # Both separator roles are placed after the lexical token groups.
        value = torch.cat([null[:, None, :], d, q, self.sep[None].expand(b, -1, -1)], 1)
        valid = F.pad(torch.cat([dok, qok], 1), (1, 2), value=True)
        for block in self.blocks:
            value = block(value, valid)
        logits = self.response(value[:, : 1 + d.shape[1]])
        return logits.masked_fill(~F.pad(dok, (1, 0), value=True)[:, :, None], -1.0e4)


def get_batch(examples, rows, labels=True):
    """Use exactly the same lexical words as the teacher's 384-position model."""
    qi, di = rows[:, 0], rows[:, 1]
    q, _, qok, ref = examples.q.batch(qi)
    d, _, dok, _ = examples.d.batch(di)
    count = 381 - qok.sum(1)
    if count.min() <= 0:
        raise ValueError("Question exceeds model limit")
    dok = dok & (torch.arange(d.shape[1])[None, :] < count[:, None])
    kw = (q, qok, d, dok, ref)
    if not labels:
        return kw
    y = torch.from_numpy(rows[:, 2:4]).long()
    valid = y.max(1).values <= dok.sum(1)
    y = torch.where(valid[:, None], y, 0)
    return kw, y


def objective(pred, gold, soft=None, visible=None, temperature=2.0, ratio=0.5):
    hard = F.cross_entropy(pred, gold)
    if soft is None:
        return hard
    if soft.shape != pred.shape or not visible[:, 0].all():
        raise ValueError("Teacher and student must agree on token positions")
    target = F.softmax((soft / temperature).masked_fill(~visible[:, :, None], -1.0e4), 1)
    learner = F.log_softmax((pred / temperature).masked_fill(~visible[:, :, None], -1.0e4), 1)
    return hard * (1 - ratio) + F.kl_div(learner, target, reduction="batchmean") * (
        0.5 * ratio * temperature**2
    )


def prefix_batch(examples, rows):
    """Explicit reader inputs, aligned coordinates and uncontextualized address states."""
    qid, did = rows[:, 0], rows[:, 1]
    q, words, qok, cls = examples.q.batch(qid)
    d, names, dok, _ = examples.d.batch(did)
    qn = qok.sum(1).numpy()
    dn = np.minimum(dok.sum(1).numpy(), 381 - qn)
    size = qn + dn + 3
    if dn.min() <= 0:
        raise ValueError("Bad reader span")
    out = torch.zeros(len(rows), int(size.max()), dtype=torch.int32)
    side = out.clone()
    out[:, 0] = 101
    for i, (a, b) in enumerate(zip(qn, dn, strict=True)):
        out[i, 1 : a + 1] = words[i, :a]
        out[i, a + 1] = 102
        out[i, a + 2 : a + b + 2] = names[i, :b]
        out[i, a + b + 2] = 102
        side[i, a + 2 : size[i]] = 1
    pos = np.arange(out.shape[1])[None, :]
    geo = {
        "question": (pos >= 1) & (pos <= qn[:, None]),
        "document": (pos >= qn[:, None] + 2) & (pos < size[:, None] - 1),
        "null": np.broadcast_to(pos == 0, out.shape),
        "qsep": pos == qn[:, None] + 1,
        "dsep": pos == size[:, None] - 1,
    }
    src = {
        "question": q[qok],
        "document": d[torch.arange(d.shape[1])[None, :] < torch.from_numpy(dn)[:, None]],
        "null": cls,
    }
    return out, side, {k: torch.from_numpy(v.copy()) for k, v in geo.items()}, src
