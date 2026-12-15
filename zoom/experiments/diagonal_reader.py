"""Bind the reviewed, pinned SpanQualifier forward to a local, verified checkpoint."""

import importlib.util
from dataclasses import dataclass
from functools import lru_cache
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from src.edge_data import digest
from src.enumeration import Request

from .enumeration_fetch import verify
from .enumeration_reference import FILE, FOLDER

COPY = "8f7b3fb01d4ad366855cb8aedceda603efaae6c001ab89b43c5fde69f7218e84"
CONFIGS = {"paper": (77, False), "card": (8, True)}
MISSING = {
    "boundary_representation.boundary_aggregation.span_enum_s.pos_id",
    "boundary_representation.boundary_aggregation.span_enum_e.pos_id",
    "span_representation.span_enum.pos_id",
    "boundary_representation.boundary_aggregation.span_scoring_s.masks_triangle",
    "boundary_representation.boundary_aggregation.span_scoring_e.masks_triangle",
    "span_representation.masks_triangle",
    "span_scoring.masks_triangle",
}


@lru_cache(maxsize=1)
def released():
    # Keep __main__ out. Do not execute a different revision without a code review.
    path = verify("spanqualifier/inference_spanqualifier_hf.py")
    spec = importlib.util.spec_from_file_location("_pinned_multi", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(config, check=True):
    from transformers import DebertaV2Config, DebertaV2Model
    from transformers.modeling_utils import no_init_weights

    m = released()
    if check and digest(FILE) != COPY:
        raise OSError("Unverified converted weights")
    verify("spanqualifier/config.json")
    conf = DebertaV2Config.from_json_file(str(FOLDER / "config.json"))
    with no_init_weights():
        encoder = DebertaV2Model(conf)
    with patch.object(m.AutoModel, "from_pretrained", return_value=encoder):
        head = m.SpanQualifier(
            base_model_name="local",
            max_span_gap=CONFIGS[config][0],
            dim2=64,
            max_len=512,
            vanilla=False,
            force_answer=False,
        )
    diff = head.load_state_dict(load_file(FILE), strict=False, assign=True)
    if diff.unexpected_keys or set(diff.missing_keys) != MISSING:
        raise ValueError(f"Unexpected checkpoint discrepancy {diff}")
    return head.eval().requires_grad_(False)


@dataclass
class TensorRequest:
    ids: torch.Tensor
    types: torch.Tensor
    mask: torch.Tensor
    start: int
    stop: int
    offsets: tuple
    clipped: bool

    @property
    def n(self):
        return self.stop - self.start

    @property
    def length(self):
        return self.ids.shape[1]

    def spans(self, positions):
        out = []
        for i, j in positions:
            if not 0 <= i <= j < self.n:
                raise ValueError("Invalid subword address")
            a, b = self.offsets[i][0], self.offsets[j][1]
            if b <= a:
                raise ValueError("Blank span")
            out.append((a, b))
        return out

    def check(self, tok, req):
        ids, types, mask, limits, table = released().build_single_features(
            tok, " ".join(req.question), " ".join(req.words), device="cpu"
        )
        if (
            not torch.equal(ids, self.ids)
            or not torch.equal(types, self.types)
            or not torch.equal(mask, self.mask)
            or limits != (self.start, self.stop - 1)
            or table[self.start : self.stop] != list(self.offsets)
        ):
            raise ValueError("Tokenization mismatch")

    def encoder(self, model):
        h = model.token_representation(
            input_ids=self.ids,
            attention_mask=self.mask,
            token_type_ids=self.types,
            output_hidden_states=False,
            return_dict=True,
        ).last_hidden_state
        return h[0, 0], h[0, self.start : self.stop]

    def original(self, model):
        return model(self.ids, self.types, self.mask, [(self.start, self.stop - 1)])[0]


def prepare(tok, req):
    if not isinstance(req, Request):
        raise TypeError("Only inference inputs are allowed")
    context = " ".join(req.words)
    t = tok(
        " ".join(req.question),
        context,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=512,
    )
    ids, mask = t["input_ids"], t["attention_mask"]
    seq = t.sequence_ids(0)
    start = seq.index(1)
    stop = seq.index(None, start)
    if seq.count(1) != stop - start or stop != ids.shape[1] - 1:
        raise ValueError("Unexpected pair")
    offsets = tuple(t["offset_mapping"][0, start:stop].tolist())
    types = t.get("token_type_ids")
    if types is None:
        types = torch.zeros_like(ids)
    clipped = bool(t.encodings[0].overflowing)
    return TensorRequest(ids, types, mask, start, stop, offsets, clipped)


def materialize(req, data, positions):
    context = " ".join(req.words)
    quoted = []
    for a, b in data.spans(positions):
        original = context[a:b]
        left = a + len(original) - len(original.lstrip())
        right = b - len(original) + len(original.rstrip())
        text = context[left:right]
        if text != original.strip():
            raise ValueError("Invalid source map")
        quoted.append((left, right, text))
    return quoted


def dense(model, cls, ctx, size):
    """Released forward through the span field, retaining the logits."""
    n = len(ctx)
    if not n <= size <= 512:
        raise ValueError("Width cannot fit the context")
    x = torch.nn.functional.pad(ctx, (0, 0, 0, size - n))[None]
    mask = (torch.arange(size) < n)[None].to(ctx.dtype)
    u, v, s, e, _, _ = model.boundary_representation(x, cls[None], mask)
    z = model.span_representation(u, v, mask)
    m, q = model.span_scoring(z, cls[None], mask)
    return s[0], e[0], m[0], q.reshape(())


def decode(logits, threshold, n):
    """Same strict threshold and tie rule without building two lists of the whole matrix."""
    if logits.ndim != 2 or not 1 <= n <= len(logits) == logits.shape[1]:
        raise ValueError("Incompatible span dimensions")
    j = logits.softmax(1).argmax(1)
    i = logits.softmax(0).argmax(0)
    k = torch.arange(len(logits))
    valid = (j >= k) & (i[j] == k) & (logits[k, j] > threshold)
    if len(logits) > n and torch.any(valid & (j >= n)):
        raise ArithmeticError("A score outside the context defeated the finite mask")
    return torch.stack((k[valid], j[valid]), 1).tolist()
