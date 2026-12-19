"""Audit extractive QA against the public tokenizer on two seen cases only."""

import json

import numpy as np
from drop_data import align, split
from drop_grade import grade
from surface_fit import MODEL, ROOT, checked
from surface_grade import decoded
from surface_public import load, spans

from common import save_json


def main():
    import torch
    from transformers import RobertaTokenizerFast

    tok = checked()
    ref = RobertaTokenizerFast(
        vocab_file=str(MODEL / "vocab.json"), merges_file=str(MODEL / "merges.txt")
    )
    model = load(MODEL)
    raw = split(tok)[0]["dev"]
    scores = json.loads((ROOT / "drop-ceiling.json").read_text())
    out = []
    with torch.inference_mode():
        for i in (0, 4):
            doc = align(tok, raw[i])
            assert len(doc.ids) <= 318
            rows = doc.question_rows
            record = scores[i]["teacher"]
            questions = [r["question"] for r in rows]
            coords = spans(model, tok, doc.ids, questions)
            current = grade(doc, tok, doc.ids, coords)
            assert current == record
            probes = []
            for j, (q, (lo, hi)) in enumerate(zip(rows, coords, strict=True)):
                prompt = q["question"]
                a = tok.encode(prompt, add_special_tokens=False).ids
                batch = ref(prompt, doc.text, return_tensors="pt")
                seq = [0, *a, 2, 2, *doc.ids.tolist(), 2]
                match = batch.input_ids[0].tolist() == seq
                if not match:
                    raise ValueError(
                        f"Different public tokenizer inputs in development case {i}/{j}"
                    )
                outputs = model(**batch)
                # Independent span enumeration on the full public input.
                start = outputs.start_logits[0].numpy()
                end = outputs.end_logits[0].numpy()
                offset = len(a) + 3
                energy = start[:, None] + end[None, :]
                active = np.arange(len(seq))
                valid = (active[:, None] >= offset) & (active[None, :] < len(seq) - 1)
                width = active[None, :] - active[:, None]
                valid &= (width >= 0) & (width < 32)
                r, s = np.unravel_index(np.where(valid, energy, -np.inf).argmax(), energy.shape)
                assert [int(r) - offset, int(s) - offset + 1] == [lo, hi]
                targets = [float(energy[u + offset, v + offset - 1]) for u, v in q["spans"]]
                entry = dict(
                    qid=q["qid"],
                    id_match=match,
                    span_match=True,
                    start=int(lo),
                    stop=int(hi),
                    logit=float(energy[r, s]),
                    best_truth=max(targets) if targets else None,
                    no_answer=float(energy[0, 0]),
                    verified=current["trace"][j]["verified"],
                )
                if j < 2:
                    entry.update(
                        predicted=decoded(tok, doc.ids[lo:hi])[:50], required=q["answers"][0][:50]
                    )
                    print(i, j, prompt[:120], entry, flush=True)
                probes.append(entry)
            out.append(dict(i=i, probes=probes))
    save_json(ROOT / "drop-teacher.json", out)


if __name__ == "__main__":
    main()
