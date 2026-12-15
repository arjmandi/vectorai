"""Produce isolated teaching arrays. No test or validation questions are loaded."""

import argparse
import json
import shutil
import time

import numpy as np
import torch

from src.edge_data import digest
from src.twins_data import (
    ARTIFICIAL,
    EXTRA,
    HOME,
    PASSAGES,
    QUERY,
    Tokenize,
    make_passages,
    make_query,
    validate_codes,
)
from src.vertex_data import D, load, text, titles
from src.vertex_study import verify

from .common import write
from .vertices_encode import encoder


@torch.inference_mode()
def project(net, z, visible):
    if visible.shape != z.shape or visible.dtype != bool:
        raise ValueError("Check expansion")
    ids = torch.from_numpy(z.astype(np.int64))
    mask = torch.from_numpy(visible.astype(np.int64))
    hidden = net[0].auto_model(ids, attention_mask=mask).last_hidden_state
    y = torch.nn.functional.normalize(net[1].linear(hidden), dim=-1)
    if not torch.isfinite(y).all() or torch.max(torch.abs(y.norm(dim=-1) - 1)) > 4e-6:
        raise ValueError("Invalid projected positions")
    return y.numpy()


@torch.inference_mode()
def audit(net, z, raw, pilot):
    if len(raw) != QUERY + 2 * EXTRA:
        raise ValueError("Incomplete question set")
    # Check every prompt, including truncation and expansion lengths.
    for j in range(0, len(raw), 256):
        x = raw[j : j + 256]
        p = net.preprocess(x, prompt=net.prompts["query"], task="query")
        block = z[j : j + len(x)]
        np.testing.assert_array_equal(p["input_ids"].numpy(), block)
        np.testing.assert_array_equal(p["attention_mask"].numpy(), validate_codes(block, False))
    b = titles("train")[0]
    doc = json.loads(text(b).read_bytes())["docs"][:16]
    p = net.preprocess(doc, prompt=net.prompts["document"], task="document")
    target = project(net, p["input_ids"].numpy(), p["attention_mask"].bool().numpy())
    direct = net(p, task="document")
    mask = direct["attention_mask"].bool().numpy()
    change = float(np.abs(direct["token_embeddings"].numpy()[mask] - target[mask]).max())
    n = 64 if pilot else QUERY
    reference = np.concatenate([load(b, "ask") for b in titles("train")], axis=0)[:n]
    return change, reference


def run(net, z, name, pilot, doc_error, reference=None):
    corpus = name == "passages"
    expected = PASSAGES if corpus else QUERY + 2 * EXTRA + ARTIFICIAL
    if len(z) != expected:
        raise ValueError("Wrong bank size")
    z = z[:192] if pilot else z
    visible = validate_codes(z, corpus)
    path = HOME / (("pilot-" if pilot else "") + name + ".npy")
    idsfile = path.with_suffix(".ids.npy")
    if not pilot and (path.exists() or idsfile.exists()):
        raise FileExistsError("Keep the original teacher target intact")
    temp = path.with_suffix(".stage")
    if shutil.disk_usage(HOME).free < 3 * 2**30 + z.size * D * 2:
        raise OSError("Insufficient scratch space")
    y = np.lib.format.open_memmap(temp, mode="w+", dtype="<f2", shape=(*z.shape, D))
    start = time.perf_counter()
    err = 0.0
    delta = 0.0
    for j in range(0, len(z), 48):
        sl = slice(j, j + 48)
        v = project(net, z[sl], visible[sl])
        if reference is not None and j < len(reference):
            r = reference[sl]
            err = max(err, float(np.max(np.abs(v[: len(r)] - r))))
        y[sl] = v
        delta = max(delta, float(np.max(np.abs(v - y[sl]))))
        if j > 0 and j % (48 * 32) == 0:
            print(name, j, len(z), round(time.perf_counter() - start, 3), flush=True)
    y.flush()
    del y
    if err > 4e-6 or doc_error > 4e-6 or delta > 0.00025:
        raise ValueError((name, err, doc_error, delta))
    temp.replace(path)
    np.save(idsfile, z, allow_pickle=False)
    return dict(
        name=name,
        n=len(z),
        length=z.shape[1],
        distinct=len(np.unique(z)),
        checked=len(reference) if reference is not None else 0,
        prompt_error=err,
        passage_error=doc_error,
        rounding=delta,
        seconds=time.perf_counter() - start,
        bytes=path.stat().st_size,
        ids=digest(idsfile),
        targets=digest(path),
    )


def main(pilot):
    torch.set_num_threads(1)
    HOME.mkdir(parents=True, exist_ok=True)
    verify("TWINS.sha256")
    verify("TWINS-BANK.sha256")
    net = encoder()
    net.eval()
    z, raw = make_query(Tokenize())
    err, ref = audit(net, z, raw, pilot)
    print("verified", len(raw), len(ref), err, flush=True)
    rows = []
    for args in ((z, "queries", ref), (make_passages(), "passages", None)):
        a, name, r = args
        rows.append(run(net, a, name, pilot, err, r))
        print(rows[-1], flush=True)
    write("twins_pilot" if pilot else "twins_bank", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", action="store_true")
    main(ap.parse_args().pilot)
