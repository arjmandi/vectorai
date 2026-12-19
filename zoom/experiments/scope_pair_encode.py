"""Use the original bookfield interpreter. No answers or owner mapping enter the encoder."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from rays_encode import pad, windows


@torch.inference_mode()
def encode(enc, part, page):
    tok = enc.tok
    items = tok(page, add_special_tokens=False, verbose=False)["input_ids"]
    query = part == "queries"
    pieces, ptr = windows(items, 254 if query else 96)
    if query and len(pieces) != len(page):
        raise ValueError("A question was truncated")
    h = np.empty((ptr[-1], 384), np.float16)
    names = ("q",) if query else ("k", "v")
    codes = {k: np.empty_like(h) for k in names}
    start = 0
    for j in range(0, len(pieces), 32):
        ids, mask, valid = pad(
            pieces[j : j + 32], tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
        )
        result = enc.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        prev = result.hidden_states[-2]
        stop = start + int(valid.sum())
        h[start:stop] = result.last_hidden_state[valid].numpy()
        for k in names:
            layer = {"q": enc.layer.query, "k": enc.layer.key, "v": enc.layer.value}[k]
            codes[k][start:stop] = layer(prev)[valid].numpy()
        start = stop
    if start != ptr[-1] or any(not np.isfinite(x).all() for x in (h, *codes.values())):
        raise ValueError("Invalid projections")
    codes["ptr"] = ptr
    codes["hidden"] = np.add.reduceat(h, ptr[:-1], axis=0, dtype=float) / np.diff(ptr)[:, None]
    if not query:
        codes["centroid"] = h.mean(axis=0, dtype=float)
    return codes, len(pieces)


def run(act):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root.parent / "bookfield"), str(root / "src")]
    from src.encoder import Encoder

    import scope_pair as kit

    kit.check(act in ("export", "verify"))
    kit.lock("SCOPE-PAIR-PLAN", "SCOPE-PAIR-INPUT", "SCOPE-PAIR-TEXTS")
    docs = kit.packed_docs()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    orig = root.parent / "bookfield" / "tmp" / "minilm"
    weights = [
        dict(file=p.name, bytes=p.stat().st_size, sha=kit.sha(p))
        for p in sorted(orig.iterdir())
        if p.is_file() and not p.name.startswith(".")
    ]
    kit.emit("encoder", weights, act)
    enc = Encoder()
    entries = []
    clock = []
    for part in ("a", "b", "queries"):
        rows = docs[part]
        begin = time.perf_counter()
        data, n = encode(enc, part, rows)
        cost = time.perf_counter() - begin
        for tag, x in data.items():
            dest = kit.HOME / f"{part}-{tag}.npy"
            if act == "export" and not dest.exists():
                tmp = dest.with_suffix(".writing")
                with tmp.open("xb") as f:
                    np.save(f, x, allow_pickle=False)
                tmp.replace(dest)
            known = np.load(dest, mmap_mode="r", allow_pickle=False)
            kit.check(known.dtype == x.dtype and np.array_equal(x, known), part, tag)
        ptr = data["ptr"]
        entries.append(
            dict(
                part=part,
                rows=len(rows),
                tokens=ptr[-1],
                blocks=n,
                largest=int(np.max(np.diff(ptr))),
                bytes=sum(z.nbytes for z in data.values()),
                digest=kit.stamp(data),
            )
        )
        clock.append(dict(part=part, seconds=cost))
        print(act, part, ptr[-1], round(cost, 3), flush=True)
        del x, data, known
    kit.emit("encoding", entries, act)
    kit.emit("encode_" + act, clock, "export")


if __name__ == "__main__":
    run(*sys.argv[1:])
