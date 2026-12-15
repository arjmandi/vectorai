"""Reproduce the upstream shuffled width sweep on the same host as the ordered reader."""

import json
import os
import sys
import time

import numpy as np

from experiments.clean_live import DIR
from experiments.laya_fetch import prepare
from src.clause_data import raw, read
from src.clause_serve import extract
from src.clean_serve import additive, payload
from src.opinion_buy import order
from src.pack_permutation import arrange


def run(stage, widths, resume):
    if stage not in ("pilot", "test"):
        raise ValueError(stage)
    artifact = prepare()
    import torch

    torch.set_num_threads(2)
    from laya_evidence import EvidenceExtractor
    from laya_evidence.experiments import nsweep_groups
    from laya_evidence.packing import prepare_document

    start = time.perf_counter()
    net = EvidenceExtractor.from_pretrained(
        str(artifact), device="cpu", precision="fp32", batch_size=8
    )
    cold = time.perf_counter() - start
    assert net.tau_default == 0.88 and net.input_cfg.max_claims_per_pass == 4
    book = read("dev" if stage == "pilot" else "test")
    docs = [{"text": x["text"], "spans": x["spans"]} for x in raw(book.name)["documents"]]
    groups = order(book.text)
    if stage == "pilot":
        groups = [groups[0][:1]]
    root = DIR / ("permutation-" + stage)
    root.mkdir(exist_ok=True, parents=True)
    for width in widths:
        if width not in (4, 17):
            raise ValueError(width)
        start = time.perf_counter()
        preps = [
            prepare_document(net.tok, d["text"], d["spans"], list(book.claims), net.input_cfg)
            for d in docs
        ]
        schedule = arrange(
            nsweep_groups(preps, width, net.input_cfg.claim_budget, seed=13),
            len(book),
            len(book.keys),
        )
        common = dict(
            seconds=time.perf_counter() - start, cold=cold, width=width, schedule=schedule
        )
        spec = root / f"groups_{width}.json"
        if resume and spec.is_file():
            assert json.loads(spec.read_bytes())["schedule"] == schedule
        else:
            spec.write_text(json.dumps(common) + "\n")
        for index, ids in enumerate(groups):
            dest = root / f"rows_{width}_{index}.npz"
            if resume and dest.is_file():
                with np.load(dest) as f:
                    assert np.array_equal(f["ids"], ids) and np.isfinite(f["u"]).all()
                continue
            part = extract(book, ids)
            start = time.perf_counter()
            out = net.engine.score([preps[k] for k in ids], groups=[schedule[k] for k in ids])
            probs = np.concatenate([r.probs.transpose(1, 0, 2) for r in out])
            u = probs[..., 1] + probs[..., 2]
            v = np.where(probs[..., 1] >= probs[..., 2], 1, 2).astype(np.int8)
            if not np.isfinite(u).all():
                raise ArithmeticError("Incomplete coverage")
            z = additive(part, u)
            answer = payload(part, u, v, net.tau_default, z)
            elapsed = time.perf_counter() - start
            bill = dict(
                width=width,
                group=index,
                documents=len(ids),
                seconds=elapsed,
                bytes=len(answer),
                **{
                    tag: sum(r.usage[tag] for r in out)
                    for tag in ("input_tokens", "passes", "groups", "windows")
                },
            )
            with open(root / f"{width}.part", "wb") as stream:
                np.savez_compressed(
                    stream, ids=ids, u=u, v=v, z=z, bill=np.asarray(json.dumps(bill))
                )
            os.replace(root / f"{width}.part", dest)
            print(stage, width, index, bill["input_tokens"], round(elapsed, 2), flush=True)
        print("complete", stage, width, len(groups), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], [17, 4], "resume" in sys.argv)
