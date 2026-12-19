"""Check full-window QA equivalence to the frozen PyTorch reference on development inputs."""

import json
import resource
from time import perf_counter as clock

import mlx.core as mx
import numpy as np
import torch
from relation_blocks import collection
from relation_head import Head, batches
from surface_fit import MODEL, ROOT, checked
from surface_public import load

from common import save_json


def main():
    tok = checked()
    doc = collection(tok)[0]["dev"][0]
    prompts = [q["question"] for q in doc.question_rows]
    model = load(MODEL)
    pilot = json.loads((ROOT / "relation-pilot.json").read_text())
    assert doc.uid == pilot["uid"] and pilot["teacher"]["top1"] == len(doc.ids)
    start = clock()
    head = Head(model)
    setup = clock() - start
    diffs = []
    with torch.inference_mode():
        for j, (_, rows, mask) in enumerate(batches(tok, doc.ids, prompts)):
            if j not in (0, 5, 21, 34, 61, 67):
                continue
            t = clock()
            out = model(input_ids=torch.from_numpy(rows), attention_mask=torch.from_numpy(mask))
            truth = np.stack([out.start_logits.numpy(), out.end_logits.numpy()], axis=2)
            elapsed = clock() - t
            t = clock()
            estimated = head.logits(rows, mask)
            dt = clock() - t
            info = dict(
                batch=j,
                length=rows.shape[1],
                rows=len(rows),
                reference_s=elapsed,
                time_s=dt,
                maximum=float(np.max(np.abs(truth - estimated))),
                relative=float(np.linalg.norm(truth - estimated) / np.linalg.norm(truth)),
            )
            print(info, flush=True)
            diffs.append(info)
    t = clock()
    coordinates = head.spans(tok, doc.ids, prompts)
    elapsed = clock() - t
    reference = np.array([q["range"] for q in pilot["teacher"]["trace"]])
    mismatches = np.flatnonzero(np.any(coordinates != reference, axis=1))
    receipt = dict(
        source=doc.uid,
        questions=len(prompts),
        batches=diffs,
        elapsed_s=elapsed,
        seconds_setup=setup,
        torch_s=pilot["teacher"]["read_s"],
        reference_includes_inverse=True,
        selected=coordinates.tolist(),
        different=mismatches.tolist(),
        version=mx.__version__,
        peak_mlx=head.peak(),
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_json(ROOT / "relation-head.json", receipt)
    print("spans", len(reference), mismatches, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    main()
