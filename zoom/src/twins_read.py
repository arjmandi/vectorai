"""Independent inference from word IDs. No teacher signals in this module."""

import csv

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .edge_data import digest
from .twins_data import HOME, validate_codes
from .twins_model import LOSSES, Flow, join
from .vertex_atlas import V
from .vertex_data import RESULTS, D, N
from .vertex_support import checked_ptr, direct

VARIANTS = ("static", *LOSSES)
REPLACE = ("query", "document", "both")
READERS = tuple(a + "_" + b for a in VARIANTS for b in REPLACE)


def restore(mode, document):
    if mode == "static":
        return None
    if mode not in LOSSES:
        raise ValueError("Check objective")
    role = "document" if document else "query"
    path = HOME / f"{role}-{mode}.safetensors"
    with (RESULTS / f"twins_{role}_{mode}_fit.csv").open() as f:
        (r,) = csv.DictReader(f)
    if r["mode"] != mode or r["role"] != role or r["sha256"] != digest(path):
        raise ValueError("Replaced student checkpoint")
    net = Flow(document)
    net.load_state_dict(load_file(path), strict=True)
    if sum(t.numel() for t in net.parameters()) != int(r["params"]) or not all(
        torch.isfinite(t).all() for t in net.parameters()
    ):
        raise ValueError("Invalid student parameters")
    return net.requires_grad_(False).eval()


def batches(lengths, capacity):
    if (
        lengths.ndim != 1
        or not len(lengths)
        or lengths.dtype.kind not in "iu"
        or lengths.min() < 3
        or lengths.max() > 300
        or not isinstance(capacity, int)
        or capacity < lengths.max()
    ):
        raise ValueError("Check input lengths")
    order = np.argsort(lengths, kind="stable")
    while len(order):
        n = capacity // int(lengths[order[-1]])
        yield order[-n:]
        order = order[:-n]


def check_codes(z, p):
    if z.ndim != 1 or not len(z) or z.dtype.kind not in "iu" or z.min() < 0 or z.max() >= V:
        raise ValueError("Check passage tokens")
    ptr = checked_ptr(p, len(z), 3)
    if (
        np.diff(ptr).max() > 300
        or np.any(z[ptr[:-1]] != 101)
        or np.any(z[ptr[:-1] + 1] != 2)
        or np.any(z[ptr[1:] - 1] != 102)
    ):
        raise ValueError("Check document boundaries")
    return ptr


def have_units(v, tol):
    flat = v.reshape(-1, D)
    for j in range(0, len(flat), 16384):
        t = flat[j : j + 16384].astype(np.float32, copy=False)
        if not np.all(np.abs(np.linalg.norm(t, axis=1) - 1.0) <= tol):
            raise ArithmeticError("Invalid unit vectors")


class Writer:
    def __init__(self, mode, pair, loader=restore):
        if mode not in VARIANTS:
            raise ValueError("Unknown rule")
        self.table = join(pair)
        if not torch.isfinite(self.table).all():
            raise ValueError("Invalid word table")
        self.query = loader(mode, False)
        self.document = loader(mode, True)
        if (self.query is None) != (mode == "static") or (self.document is None) != (
            mode == "static"
        ):
            raise ValueError("Check contextual models")

    def block(self, z, vis, document):
        x = self.table[torch.from_numpy(z.astype(np.int64, copy=False))]
        layer = self.document if document else self.query
        if layer is None:
            return F.normalize(x[..., D:] if document else x[..., :D], dim=-1).numpy()
        return layer(x, torch.from_numpy(vis)).numpy()

    @torch.inference_mode()
    def ask(self, z):
        output = self.block(z, validate_codes(z, False), False)
        if output.shape != (len(z), N, D) or output.dtype != np.float32:
            raise ArithmeticError("Invalid query shape")
        have_units(output, 0.00001)
        return np.ascontiguousarray(output)

    @torch.inference_mode()
    def book(self, z, p, capacity=4096):
        p = check_codes(z, p)
        lengths = np.diff(p)
        out = np.empty((len(z), D), dtype="<f2")
        for idx in batches(lengths, capacity):
            slot = np.arange(lengths[idx].max())[None, :]
            use = slot < lengths[idx, None]
            orig = (p[idx, None] + slot)[use]
            words = np.zeros(use.shape, dtype=np.uint16)
            words[use] = z[orig]
            out[orig] = self.block(words, use, True)[use]
        have_units(out, 0.001)
        return out


def evaluate(ask, book, p):
    if book.dtype != np.float16:
        raise ValueError("Expected a binary16 record")
    return direct(ask, book, p, gradient=False)
