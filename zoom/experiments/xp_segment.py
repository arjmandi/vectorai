"""Use the published sentence splitter in a separate environment, without question labels."""

import json
import sys
from pathlib import Path


def run(folder, mode):
    import spacy
    import xx_sent_ud_sm

    if spacy.__version__ != "3.8.11" or xx_sent_ud_sm.__version__ != "3.8.0":
        raise RuntimeError("Unexpected sentence model or runtime")
    if mode not in ("export", "verify"):
        raise ValueError(mode)
    path = Path(folder)
    texts = json.loads((path / "sections.json").read_bytes())
    model = xx_sent_ud_sm.load()
    # Different mini-batches verify that the input geometry is stable.
    n = 48 if mode == "export" else 23
    boundaries = {}
    for i, (tag, doc) in enumerate(
        zip(texts, model.pipe(texts.values(), batch_size=n), strict=True)
    ):
        if doc.text != texts[tag]:
            raise RuntimeError("Text was altered")
        spans = [(s.start_char, s.end_char) for s in doc.sents]
        if i % 127 == 0:
            flat = [(s.start_char, s.end_char) for s in model(doc.text).sents]
            if flat != spans:
                raise RuntimeError("Sentence boundaries disagree")
        boundaries[tag] = spans
        if i % 1500 == 0:
            print(mode, "segment", i, len(texts), flush=True)
    out = path / "spans.json"
    buf = json.dumps(boundaries, separators=(",", ":"), sort_keys=True).encode()
    if mode == "export" and not out.exists():
        with out.open("xb") as f:
            f.write(buf)
    if out.read_bytes() != buf:
        raise RuntimeError("Replayed boundary mismatch")


if __name__ == "__main__":
    run(*sys.argv[1:])
