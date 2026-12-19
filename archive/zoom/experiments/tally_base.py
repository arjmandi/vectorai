"""Independent short-example comparison with the unfitted release in Transformers."""

import argparse

import numpy as np

from src.enumeration import records
from src.tally_data import BASE, HOME, batch, encode, verify_base
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source


def examples():
    # Order is frozen by the archive. No reserve or public validation example is eligible.
    data = []
    for r in records("train", labeled=False):
        if not r.x.held and len(r.x.words) < 128:
            v = encode(r.x, verify=True)
            if v.work()[0] <= 128:
                data.append(v)
        if len(data) == 8:
            return batch(data)
    raise ArithmeticError("Short cases missing")


def reference(rows):
    import torch
    from safetensors.torch import load_file
    from transformers import RobertaConfig, RobertaForQuestionAnswering

    torch.set_num_threads(2)
    cfg = RobertaConfig.from_json_file(str(BASE / "config.json"))
    cfg._attn_implementation = "eager"
    model = RobertaForQuestionAnswering(cfg)
    weights = load_file(BASE / "model.safetensors")
    del weights["roberta.embeddings.position_ids"]
    model.load_state_dict(weights, strict=True)
    model.eval()
    with torch.inference_mode():
        out = model(
            input_ids=torch.from_numpy(rows.ids).long(),
            attention_mask=torch.from_numpy(rows.visible).long(),
        )
    values = np.stack([out.start_logits.numpy(), out.end_logits.numpy()], axis=2)
    # Index independently in two dimensions.
    score = np.empty((*rows.left.shape, 2), "f")
    for i, r in enumerate((rows.left, rows.right)):
        score[:, :, i] = values[rows.pieces, r % values.shape[1], i] - values[rows.pieces, 0, i]
    return np.where(rows.valid[:, :, None], score, 0.0)


def device(rows, path):
    import mlx.core as mx

    from src.tally_model import arrays, base, forward

    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(200 * 1024**2)
    with np.load(path) as a:
        if not np.array_equal(a["ids"], rows.ids) or not np.array_equal(a["valid"], rows.valid):
            raise ArithmeticError("Reference layout changed")
        ref = a["scores"]
    w, t = base()
    data = arrays(rows)
    stats = []
    for label, dtype, tol in (("fp32", mx.float32, 0.002), ("fp16", mx.float16, 0.5)):
        outs = forward(w, t, data, dtype=dtype)
        z = np.array(outs[-1][0])
        if not np.isfinite(z).all() or z.shape != ref.shape:
            raise ArithmeticError("Invalid output")
        for idx in (0, 1):
            partial = forward(w, t, data, dtype=dtype, stop=4 * (1 + idx))
            for a, b in zip(partial[-1], outs[idx], strict=True):
                if not np.allclose(np.array(a), np.array(b), rtol=0, atol=1e-5):
                    raise ArithmeticError("Earlier output saw a later layer")
        gap = abs(z - ref)[rows.valid]

        def winner(u):
            return np.where(rows.valid[..., None], u, -np.inf).argmax(1)

        if gap.max() > tol:
            raise ArithmeticError(f"Check precision {label} {gap.max()}")
        stats.append(
            dict(
                dtype=label,
                requests=len(z),
                words=int(rows.valid.sum()),
                pieces=int(rows.visible.sum()),
                trainable=sum(v.size for v in w.values()),
                frozen=t.size,
                max_error=float(gap.max()),
                mean_error=float(gap.mean()),
                same_argmax=int((winner(z) == winner(ref)).sum()),
                decisions=2 * len(z),
            )
        )
        print(label, stats[-1], flush=True)
    write("tally_base", stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", choices=["reference", "device"])
    work = parser.parse_args().work
    verify("TALLY-PLAN.sha256")
    verify("TALLY-SIZES.sha256")
    verify_base()
    check_source("MultiSpanQA_expand_data.zip")
    rows = examples()
    HOME.mkdir(exist_ok=True, parents=True)
    path = HOME / "check.npz"
    if work == "reference":
        out = reference(rows)
        np.savez(path, ids=rows.ids, valid=rows.valid, scores=out)
        print("checked", len(out), int(rows.valid.sum()), flush=True)
    else:
        device(rows, path)


if __name__ == "__main__":
    main()
