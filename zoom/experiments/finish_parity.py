"""Optional, hash-pinned check against the authors' scorer and token packing."""

import ast
import gc
import importlib.util
import os

import numpy as np

from src.finish_lean import Compressor, padded
from src.finish_segments import Paragraph

from .common import write
from .fetch import download, sha
from .finish_fetch import HOME, fetch
from .finish_roster import catalog, names

REV = "b7993885c7c6421451df610ce7be87e23f2c621c"
ORIGINALS = {
    "models/compressor.py": "5245cd88139484f618c7c2b80f931d8990f34d58e2bae88c0a04cb104d49b840",
    "sft/dataset.py": "a1887ea68f2e31cfc426463340413e6055206ab4c93b35e92339e8f8e05c88ae",
}


def sources():
    base = HOME.parent / "reference"
    for name, digest in ORIGINALS.items():
        p = download(
            f"https://raw.githubusercontent.com/dltmddbs100/LEAN/{REV}/src/{name}",
            base / name.split("/")[-1],
        )
        if sha(p) != digest:
            raise ValueError("Reference check requires the reviewed upstream files")
    return base


def compare():
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    torch.set_num_threads(1)
    fetch()
    folder = sources()
    spec = importlib.util.spec_from_file_location("lean_reference", folder / "compressor.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    # The input module also imports a training package. Isolate only tokenize_passage.
    p = folder / "dataset.py"
    tree = ast.parse(p.read_bytes())
    (node,) = [
        a for a in tree.body if isinstance(a, ast.FunctionDef) and a.name == "tokenize_passage"
    ]
    code = "from __future__ import annotations\n" + ast.unparse(node)
    local = {"torch": torch}
    exec(compile(code, str(p), "exec"), local)
    split = local["tokenize_passage"]
    name = names()[16]
    x, list_ = catalog(16)
    net = Compressor(HOME)
    prompts = []
    for i, levels in list_[:3]:
        q = x["questions"][i]
        for j in levels[-1][:6]:
            text = list(Paragraph.from_text(x["docs"][j]).content)
            text[0] = name + "\n" + text[0]
            prompts.append((q, text))
    prompts.extend(
        [
            ("Where?", ["There."] * 7),
            ("What happened?", ["A long sentence with many words. " * 200, "No.", "Last."]),
            ("When?", ["Long. " * 122, "Long. " * 126, "Last. " * 6]),
        ]
    )
    pairs = []
    for query, doc in prompts:
        data = split(net.t, query, doc)
        row = net.inputs(net.tokens([query])[0], net.tokens(doc))
        for value, s in zip(
            padded([row], net.t.pad_token_id, 512),
            ["input_ids", "attention_mask", "sentence_ids"],
            strict=True,
        ):
            np.testing.assert_array_equal(value[0], data[s].numpy())
        pairs.append(row)
    dynamic = []
    fixed = []
    for m in range(0, len(prompts), 4):
        items = pairs[m : m + 4]
        dynamic.extend(net.evaluate(items)[0])
        fixed.extend(net.evaluate(items, 512)[0])
    del net
    gc.collect()
    ref = official.SentenceCompressor.from_checkpoint(
        HOME, local_files_only=True, attn_implementation="sdpa"
    ).eval()
    records = []
    with torch.inference_mode():
        for k, it in enumerate(pairs):
            ids, mask, owner = (
                torch.from_numpy(a) for a in padded([it], ref.encoder.config.pad_token_id, 512)
            )
            target = ref(ids, mask, owner, it.count)[0].numpy()
            for variant, z in [("padded", fixed[k]), ("dynamic", dynamic[k])]:
                d = abs(target - z)
                mismatch = int((target.argmax(1) != z.argmax(1)).sum())
                records.append(
                    dict(
                        row=k,
                        case=variant,
                        tokens=len(it.tokens),
                        sentences=it.count,
                        cut=int(it.cut),
                        mae=d.mean(),
                        maximum=d.max(),
                        differences=mismatch,
                    )
                )
    write("finish_reference", records)
    print(
        "checked",
        len(prompts),
        sum(r.count for r in pairs),
        max(r["maximum"] for r in records),
        sum(r["differences"] for r in records),
        flush=True,
    )
    if any(v["differences"] or v["maximum"] > 0.005 for v in records):
        raise ArithmeticError("Check packing and pooling against the original implementation")


if __name__ == "__main__":
    compare()
