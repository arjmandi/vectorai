"""Independent CLS verification against eager FP32 Transformers. No retrieval labels."""

import sys
from time import perf_counter as clock

import numpy as np

from src.novel_bge import BGE, DIM, LEVELS, STORAGE, probes, qualify, verified_files
from src.novel_control_data import check, stamp, tokenizer
from src.velocity_store import check_seals

from .novel_control_inputs import by_book, emit, save, source


def reference(inputs, act):
    import torch
    from transformers import AutoModel

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model, info = AutoModel.from_pretrained(
        str(BGE),
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        attn_implementation="eager",
        dtype=torch.float32,
    )
    model.eval()
    for group in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        bad = [
            k
            for k in info.get(group, [])
            if k not in ("embeddings.position_ids", "pooler.dense.bias", "pooler.dense.weight")
        ]
        check(not bad, group, bad)
    check(model.config.hidden_size == DIM and model.config.num_hidden_layers == 24)
    parts = []
    with torch.inference_mode():
        for j, (ids, mask) in enumerate(inputs):
            v = model(
                input_ids=torch.tensor(ids, dtype=torch.long),
                attention_mask=torch.tensor(mask, dtype=torch.long),
            )
            x = v.last_hidden_state[:, 0].contiguous().numpy()
            check(x.shape == (len(ids), DIM) and np.isfinite(x).all())
            parts.append(x)
            print("cpu", j, ids.shape, flush=True)
    data = dict(ref=np.concatenate(parts))
    save(STORAGE / "reference.npz", data, act)
    return data["ref"]


def model(level):
    import mlx.core as mx

    from src.net import Net

    check(level in LEVELS)
    net = Net("novel_bge", dtype=mx.float32 if level == "fp32" else mx.float16)
    check(net.h == 16 and net.d == 64 and net.layers == 24 and net.pad == 0)
    return net


def probe(inputs, level):
    with np.load(STORAGE / "reference.npz") as f:
        ref = f["ref"]
    check(stamp(dict(ref=ref)) == by_book("novel_controls_bge_reference", 24)["output"])
    net = model(level)
    collected = []
    for ids, mask in inputs:
        x = net.predict(ids, visible=mask)
        y = net.predict(ids, visible=mask)
        alt = np.where(mask, ids, 2098).astype("i")
        check(np.array_equal(alt[mask], ids[mask]))
        z = net.predict(alt, visible=mask)
        collected.append((x, y, z))
    all_rows = [np.concatenate(v) for v in zip(*collected, strict=True)]
    rec = []
    for j, (x, y, z) in enumerate([*collected, all_rows]):
        w = inputs[j][0].shape[1] if j < len(inputs) else 0
        ref_j = ref[4 * j : 4 * j + 4] if w else ref
        rec.append(
            dict(
                book=24,
                level=level,
                case=j,
                width=w,
                n=len(x),
                **qualify(level, x, y, z, ref_j),
                output=stamp(dict(out=x)),
            )
        )
    return rec


def run(stage, act):
    check(act in ("export", "verify") and stage in ("reference", *LEVELS))
    check_seals("NOVEL-BGE-PLAN", "NOVEL-BGE-CHECK", "NOVEL-CONTROLS-INPUTS", "NOVEL-CONTROLS-CODE")
    verified_files()
    STORAGE.mkdir(parents=True, exist_ok=True)
    inputs = list(probes(source(24, tokenizer())))
    t = clock()
    if stage == "reference":
        y = reference(inputs, act)
        rows = [dict(book=24, n=len(y), output=stamp(dict(ref=y)))]
    else:
        check_seals("NOVEL-BGE-REFERENCE")
        rows = probe(inputs, stage)
    emit("bge_" + stage, rows, act)
    print(act, stage, rows[-1], clock() - t, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
