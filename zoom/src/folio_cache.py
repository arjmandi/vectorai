"""Read-only prefix banks. A new request may append tokens but never alter the prefix."""

from dataclasses import dataclass

import mlx.core as mx

from .folio_data import KEEP_LEFT, KEEP_RIGHT
from .folio_fit import Fit, addresses, rankings, synthesize
from .folio_mask import causal


@dataclass(frozen=True)
class Bank:
    offset: int
    key: mx.array | tuple
    value: mx.array | tuple
    bias: mx.array | None = None

    def __post_init__(self):
        if type(self.key) is not type(self.value):
            raise ValueError("Mixed precision encodings")
        x = self.arrays()
        if self.packed:
            if len(self.key) != 3 or len(self.value) != 3 or self.bias is not None:
                raise ValueError("Invalid packed bank")
            a, b, c = self.key
            if (
                a.dtype != mx.uint32
                or a.ndim != 3
                or a.shape[-1] % 8
                or b.shape != c.shape
                or b.shape != (*a.shape[:2], a.shape[-1] // 8)
                or b.dtype != c.dtype
            ):
                raise ValueError("Expected affine four-bit groups of size 64")
            if any(
                k.shape != v.shape or k.dtype != v.dtype
                for k, v in zip(self.key, self.value, strict=True)
            ):
                raise ValueError("Inconsistent codes")
        elif self.key.shape != self.value.shape or self.key.dtype != self.value.dtype:
            raise ValueError("Inconsistent key-value bank")
        if x[0].ndim != 3 or min(x[0].shape) <= 0 or x[0].shape[1] > self.offset:
            raise ValueError("Offset should refer to the unmodified prefix")
        if self.bias is not None and (
            self.bias.shape != x[0].shape[:2] or self.bias.dtype != mx.float32
        ):
            raise ValueError("Expected one float32 log weight per retained position per head")

    @property
    def packed(self):
        return isinstance(self.key, tuple)

    @property
    def length(self):
        return self.arrays()[0].shape[1]

    def arrays(self):
        if self.packed:
            return [*self.key, *self.value]
        return [self.key, self.value] + ([] if self.bias is None else [self.bias])

    @property
    def size(self):
        return sum(x.nbytes for x in self.arrays())

    def unpack(self):
        if self.packed:
            return tuple(mx.dequantize(*v, group_size=64, bits=4) for v in (self.key, self.value))
        return self.key, self.value

    def quantize(self):
        if self.packed or self.bias is not None or self.key.shape[-1] % 64:
            raise ValueError("Need a dense, unweighted bank and aligned head width")
        return Bank(
            self.offset, *(tuple(mx.quantize(x, group_size=64, bits=4)) for x in self.arrays())
        )

    def interior(self):
        if (
            self.packed
            or self.bias is not None
            or self.length != self.offset
            or self.length <= KEEP_LEFT + KEEP_RIGHT
        ):
            raise ValueError("Start from the full bank")
        return tuple(v[:, KEEP_LEFT:-KEEP_RIGHT] for v in self.arrays())

    def replace(self, key, value, bias):
        self.interior()

        def restore(v, mid):
            return mx.concatenate([v[:, :KEEP_LEFT], mid, v[:, -KEEP_RIGHT:]], axis=1)

        if bias is not None:
            bias = restore(mx.zeros(self.key.shape[:2], dtype=mx.float32), bias)
        return Bank(self.offset, restore(self.key, key), restore(self.value, value), bias)

    def update_and_fetch(self, keys, values):
        # The model asks exactly once per layer. Its caller owns the suffix.
        if (
            keys.ndim != 4
            or keys.shape[0] != 1
            or keys.shape != values.shape
            or keys.shape[1] != self.arrays()[0].shape[0]
        ):
            raise ValueError("Expected one new suffix")
        k, v = self.unpack()
        return mx.concatenate([k[None], keys], axis=2), mx.concatenate([v[None], values], axis=2)

    def mask(self, t, repeats):
        if min(t, repeats) < 1:
            raise ValueError("Empty suffix or group")
        if self.bias is None:
            return causal(self.length, t)
        # Generated suffix keys have unit weight. Future keys receive exactly zero probability.
        heads, n = self.bias.shape
        mask = mx.concatenate([self.bias, mx.zeros((heads, t), dtype=mx.float32)], axis=1)
        b = mx.repeat(mask, repeats, axis=0)[None, :, None, :]
        allowed = mx.arange(n + t)[None, :] <= n + mx.arange(t)[:, None]
        return mx.where(allowed[None, None], b, -mx.inf).astype(self.key.dtype)


def validate(banks):
    if not banks or len({b.offset for b in banks}) != 1 or len({b.length for b in banks}) != 1:
        raise ValueError("Incomplete memory")
    a = [mx.isfinite(x).all() for bank in banks for x in bank.arrays() if x.dtype != mx.uint32]
    if not mx.all(mx.stack(a)).item():
        raise ArithmeticError("Nonfinite cache entry")


def prioritize(banks, rule, probes=None, limit=128):
    if (
        rule not in ("peak", "keydiff")
        or rule == "peak"
        and (probes is None or len(probes) != len(banks))
    ):
        raise ValueError("Invalid ranking method")
    for pos, bank in enumerate(banks):
        k, _ = bank.interior()
        idx = rankings(rule, k, None if probes is None else probes[pos], limit)
        mx.eval(idx)
        yield idx


def compact(banks, rule, size, options=None, order=None, probes=None, limit=128):
    if options is None:
        options = Fit("raw")
    if options.method != "raw" and (probes is None or len(probes) != len(banks)):
        raise ValueError("Missing query probes")
    if order is not None and len(order) != len(banks):
        raise ValueError("Length mismatch")
    for i, bank in enumerate(banks):
        k, v = bank.interior()
        j = addresses(rule, k, size, None if order is None else order[i])
        q = None if probes is None else probes[i]
        clean = bank.replace(*synthesize(q, k, v, j, options, limit))
        mx.eval(*clean.arrays())
        yield clean


def low_precision(banks):
    for bank in banks:
        b = bank.quantize()
        mx.eval(*b.arrays())
        yield b
