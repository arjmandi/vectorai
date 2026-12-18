"""Independent frozen reader execution. No query group or human answers in its inputs."""

import numpy as np

from .data import CACHE
from .guten import check
from .rowan_data import digest
from .sumac_data import table
from .tamarind import BLOCKS, DEPTHS, HOME, POOLS, SIDES, WIDTH, Lexical, fingerprint

BATCH = dict(doc=16, query=64)
LIMIT = 2e-3


def source(part, side):
    (r,) = [t for t in table("tamarind_inputs") if (t["part"], t["side"]) == (part, side)]
    x = Lexical.load(part, side)
    check(fingerprint(x.ids, x.ptr, x.slots) == r["sha_tokens"])
    freq = (x if side == "doc" else Lexical.load(part, "doc")).idf()
    check(fingerprint(freq) == r["idf"] and len(x.length) == int(r["rows"]))
    return x, freq


def path(part, side):
    check(part in BLOCKS and side in SIDES)
    return HOME / f"{part}_{side}.npy"


def open_record(r):
    f = path(r["part"], r["side"])
    check(f.stat().st_size == int(r["bytes"]) and digest(f) == r["sha"])
    y = np.load(f, mmap_mode="r")
    check(y.shape == (len(DEPTHS), len(POOLS), int(r["rows"]), WIDTH))
    check(y.dtype == np.float16 and fingerprint(y) == r["values"])
    check(np.isfinite(y).all() and (abs(y).max(axis=-1) > 0).all())
    return y


def batches(x, side):
    size = BATCH[side]
    order = np.argsort(x.length, kind="stable")
    return [order[a : a + size] for a in range(0, len(order), size)]


def anchors(x, side):
    b = batches(x, side)
    return {i: b[i] for i in sorted({0, len(b) // 2, len(b) - 1})}


def load_model(eager=False):
    import torch
    from transformers import BertForQuestionAnswering

    torch.set_num_threads(1)
    w = CACHE / "reader"
    check({r["weights"] for r in table("tamarind_inputs")} == {digest(w / "model.safetensors")})
    check({r["config"] for r in table("tamarind_inputs")} == {digest(w / "config.json")})
    kind = "eager" if eager else "sdpa"
    model = (
        BertForQuestionAnswering.from_pretrained(
            w, local_files_only=True, dtype=torch.float32, attn_implementation=kind
        )
        .eval()
        .bert
    )
    check(model.config._attn_implementation == kind)
    check(not model.training and len(model.encoder.layer) == max(DEPTHS))
    return model


def forward(model, packed, replace=0, slow=False):
    import torch

    ids, ty, pos, means = packed
    ok = ids != 0
    check(0 <= replace < model.config.vocab_size)
    with torch.inference_mode():
        out = model(
            input_ids=torch.from_numpy(np.where(ok, ids, replace)).long(),
            token_type_ids=torch.from_numpy(ty).long(),
            position_ids=torch.from_numpy(pos)[None].long(),
            attention_mask=torch.from_numpy(ok).long(),
            output_hidden_states=True,
        ).hidden_states
        check(len(out) == 1 + max(DEPTHS))
        if slow:
            y = np.empty((len(DEPTHS), len(POOLS), len(ids), WIDTH), dtype="d")
            for j, k in enumerate(DEPTHS):
                for i in range(len(ids)):
                    for m, w in enumerate(means[i]):
                        mask = w > 0
                        y[j, m, i] = np.average(
                            out[k][i].numpy()[mask].astype("d"), axis=0, weights=w[mask]
                        )
        else:
            weight = torch.from_numpy(means)
            y = torch.stack([weight.bmm(out[k]) for k in DEPTHS]).permute(0, 2, 1, 3).numpy()
        check(np.isfinite(y).all())
        return np.ascontiguousarray(y)


def audit(model, ref, side):
    x, freq = source("fit", side)
    idx = np.argsort(x.length, kind="stable")[np.linspace(0, len(x.length) - 1, 16, dtype=int)]
    data = x.pack(idx, side, freq)
    a = forward(model, data)
    check(np.array_equal(a, forward(model, data)))
    other = tuple(row.copy() for row in data)
    mask = other[0][1:] != 0
    other[0][1:][mask] = 100
    check(np.array_equal(a[:, :, 0], forward(model, other)[:, :, 0]))
    single = np.concatenate([forward(model, x.pack([i], side, freq)) for i in idx], axis=2)
    comparisons = dict(
        eager=forward(ref, data, slow=True),
        single=single,
        padding=forward(model, data, replace=100),
        half=a.astype("e").astype("f"),
    )
    rows = []
    for j, depth in enumerate(DEPTHS):
        for k, pool in enumerate(POOLS):
            y = a[j, k]
            delta = {key: float(np.max(abs(y - z[j, k]))) for key, z in comparisons.items()}
            check(max(delta.values()) < LIMIT, f"{side} {depth} {pool} parity {delta}")
            rows.append(
                dict(
                    side=side,
                    depth=depth,
                    pool=pool,
                    n=len(idx),
                    norm=float(np.linalg.norm(y, axis=1).mean()),
                    repeat=0,
                    neighbor=0,
                    **delta,
                    values=fingerprint(y),
                )
            )
    return rows
