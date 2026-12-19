"""Reference forward pass for boundary tokens, padding, local attention and long context."""

import sys
import warnings

import numpy as np

from src.data import RESULTS
from src.fable_encoder import unit
from src.guten import Shelf, check
from src.pool import WRITERS, encode, masks, pack, plan
from src.velocity_store import check_seals

from .common import write
from .pool_data import HASHES, fetch

TEXTS = [
    "A bell sounded across the water.",
    "Why did they close the library early on Friday?",
    "  A narrow path led behind the library’s façade — past its door.",
    "Le pont, fermé. 明朝は雨が降るそうです。 أين البيت؟",
    "It was an unusually cold day for September. " * 22 + "Then autumn came.",
    "She sailed on for three whole days, searching for the lantern. " * 34,
    "It was the kitchen door that the visitor opened. " * 58,
]


def reference(k, root):
    import torch
    from transformers import AutoModel

    torch.set_num_threads(1)
    options = dict(
        trust_remote_code=False,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    if k == "bekko":
        options["reference_compile"] = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*reference_compile.*")
        model = AutoModel.from_pretrained(root, **options).eval()

    def run(x, length):
        visible = np.arange(x.shape[-1])[None, :] < length[:, None]
        with torch.no_grad():
            return (
                model(
                    input_ids=torch.tensor(x, dtype=torch.long),
                    attention_mask=torch.tensor(visible, dtype=torch.long),
                )
                .last_hidden_state.cpu()
                .numpy()
            )

    return run


def compare(k):
    import mlx.core as mx

    from src.pool_engine import Engine

    root = fetch(k)
    run = reference(k, root)
    shelf = Shelf.build(TEXTS)
    outputs = []
    for bits, typ in [(32, mx.float32), (16, mx.float16)]:
        engine = Engine(k, root, typ)
        events = plan(engine, TEXTS, shelf)
        for g, (keep, x, lengths) in enumerate(pack(events)):
            expected = run(x, lengths)
            states, means = engine.hidden(x, lengths)
            obs = np.array(states.astype(mx.float32))
            valid = np.arange(x.shape[-1])[None, :] < lengths[:, None]
            check(np.isfinite(obs).all() and np.isfinite(expected).all())
            exp = np.where(valid[:, :, None], expected, 0.0).sum(axis=1) / lengths[:, None]
            mask, _, (a, b) = masks(events, keep, x.shape[1])
            target = (mask @ expected)[a, b]
            region = engine.regions(states, mask)[a, b]
            hidden = obs[valid] - expected[valid]

            def cosine(v, w):
                return float(np.max(np.abs(1 - np.sum(unit(v) * unit(w), axis=1))))

            outputs.append(
                dict(
                    model=k,
                    bits=bits,
                    group=g,
                    sha=HASHES[k]["model.safetensors"],
                    calls=len(keep),
                    tokens=int(lengths.sum()),
                    length=int(max(lengths)),
                    regions=len(a),
                    maximum=float(np.max(abs(hidden))),
                    rms=float(np.mean(hidden**2) ** 0.5),
                    mean_error=cosine(means, exp),
                    region_error=cosine(region, target),
                )
            )
        yes, local, stats = encode(engine, TEXTS, shelf)
        check(np.isfinite(local).all() and len(yes) == len(TEXTS) and stats["pieces"] > 0)
    return outputs


def main(trial):
    if not trial:
        check_seals("POOL-PLAN", "POOL-CORE", "POOL-PARITY-CODE")
    rows = []
    for k in WRITERS:
        scores = compare(k)
        for r in scores:
            print(r, flush=True)
        rows += scores
    for r in rows:
        bound = 1e-5 if r["bits"] == 32 else 1e-3
        check(max(r["mean_error"], r["region_error"]) <= bound)
    if not trial:
        check(not (RESULTS / "pool_parity.csv").exists())
        write("pool_parity", rows)


if __name__ == "__main__":
    check(sys.argv[1:] in (["trial"], ["run"]))
    main(sys.argv[1] == "trial")
