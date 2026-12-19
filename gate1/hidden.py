"""Fit one shared, training-only projection and reader for all three tasks."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from common import CACHE, MINILM, OUTPUT, TASKS, digest, save_array, save_json, verify
from interpreter import answer, decode
from stories import attributes, parse, questions, text

DIM = 24
PROJECTION = CACHE / "projection.npz"
READER = CACHE / "reader.npy"


def contextual(lines):
    """Four position pools of the encoder's final contextual states. CPU only."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(2)
    verify(MINILM / "model.safetensors")
    verify(MINILM / "tokenizer.json")
    tokenizer = AutoTokenizer.from_pretrained(MINILM, local_files_only=True)
    net = AutoModel.from_pretrained(
        MINILM, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(lines), 64):
            batch = tokenizer(lines[start : start + 64], padding=True, return_tensors="pt")
            h = net(**batch).last_hidden_state
            n = batch["attention_mask"].sum(dim=1) - 3  # CLS, period, SEP
            row = torch.arange(len(n))
            assert (batch["input_ids"][row, n + 1] == tokenizer.convert_tokens_to_ids(".")).all()
            mask = torch.arange(h.shape[1])[None, :] <= n[:, None]
            mask[:, 0] = False
            mean = (mask[:, :, None] * h).sum(1) / n[:, None]
            output.append(torch.cat([h[:, 1], h[:, 2], h[row, n], mean], dim=1).numpy())
    return np.concatenate(output).astype(np.float64)


def raw_states(lines):
    """Deduplicate computation within one split only. No clause IDs reach the reader."""
    distinct, inverse = np.unique(lines, return_inverse=True)
    cache_id = hashlib.sha256("\n".join(distinct).encode()).hexdigest()[:16]
    path = CACHE / f"hidden-{cache_id}.npy"
    if not path.exists():
        save_array(path, contextual(distinct.tolist()))
    return np.load(path)[inverse]


def fit_projection(raw, labels, kind):
    """Build the public latent axes from distinct training statements only."""
    center = raw.mean(axis=0)
    x = raw - center
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    if kind == "pca":
        basis = vt[:DIM].T
    elif kind == "semantic":
        # Separate the linear role subspace. Fill unused axes using variance.
        w = (vt.T * (s / (s * s + 0.001 * s[0] ** 2))) @ (u.T @ labels)
        q, sigma, _ = np.linalg.svd(w, full_matrices=False)
        q = q[:, sigma > sigma[0] * 1e-8]
        assert q.shape[1] < DIM
        residual = x - (x @ q) @ q.T
        _, _, other = np.linalg.svd(residual, full_matrices=False)
        basis = np.column_stack([q, other[: DIM - q.shape[1]].T])
    else:
        raise ValueError("Unknown basis")
    assert np.allclose(basis.T @ basis, np.eye(DIM), atol=1e-8)
    basis *= 0.5 / (x @ basis).std(axis=0, keepdims=True)
    state = x @ basis
    train = np.column_stack([state, np.ones(len(state))])
    reader = np.linalg.lstsq(train, labels, rcond=1e-10)[0]
    return center, basis, reader


def train_check(documents, raw, names, model):
    center, basis, reader = model
    codes = (raw - center) @ basis
    index = {x: i for i, x in enumerate(names)}
    results = {}
    for task, doc in documents.items():
        qs = questions(task, "train")
        facts = decode(codes[[index[x] for x in doc]], reader)
        truth = list(map(parse, doc))

        def grade(fc, qs=qs):
            out = [answer(fc, q.question, q.prefix) for q in qs]
            return {
                "answers": sum(p.answer == q.answer for p, q in zip(out, qs, strict=True)),
                "traces": sum(
                    set(p.evidence) == set(q.support) for p, q in zip(out, qs, strict=True)
                ),
            }

        results[str(task)] = {
            "statements": len(doc),
            "questions": len(qs),
            "facts": sum(f == g for f, g in zip(facts, truth, strict=True)),
            "states": grade(facts),
            "literal": grade(truth),
        }
    return results


def train(kind, write=False):
    docs = {task: text(task, "train") for task in TASKS}
    names = sorted(set().union(*docs.values()))
    raw = raw_states(names)
    labels = attributes(names)
    spec = fit_projection(raw, labels, kind)
    report = train_check(docs, raw, names, spec)
    report.update({"training_types": len(names), "projection": kind, "width": DIM})
    save_json(OUTPUT / f"train-{kind}.json", report)
    if write:
        center, basis, reader = spec
        np.savez(PROJECTION, center=center, basis=basis)
        save_array(READER, reader)
        for file in (PROJECTION, READER):
            report[file.name] = {"sha256": digest(file), "bytes": file.stat().st_size}
        report["encoder_files"] = {
            p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(Path(MINILM).iterdir())
            if p.is_file()
        }
        save_json(OUTPUT / "shared.json", report)
    print(report, flush=True)


def trajectory_path(task, split):
    return CACHE / f"state-{task}-{split}.npy"


def project(split):
    with np.load(PROJECTION) as f:
        center, basis = f["center"], f["basis"]
    records, offset = {}, 0
    docs = {task: text(task, split) for task in TASKS}
    raw = raw_states([d for doc in docs.values() for d in doc])
    for task, doc in docs.items():
        trajectory = (raw[offset : offset + len(doc)] - center) @ basis
        path = trajectory_path(task, split)
        save_array(path, trajectory)
        records[str(task)] = {"shape": list(trajectory.shape), "sha256": digest(path)}
        offset += len(doc)
    save_json(OUTPUT / f"states-{split}.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basis", choices=("pca", "semantic"))
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--project", choices=("train", "test"))
    a = p.parse_args()
    if a.basis:
        train(a.basis, a.freeze)
    if a.project:
        project(a.project)
