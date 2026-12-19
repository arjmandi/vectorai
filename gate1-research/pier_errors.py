"""Compare reconstructed words and receipt counts for the original demo only."""

import json

import numpy as np
from pier_run import CAP, MODES
from pier_story import HERE, document
from qa_data import checked_model
from qa_isolate import worker
from qa_run import names

from common import save_json, verify


def main():
    tok = checked_model()
    results = {}
    with worker() as client:
        for i, v in enumerate(("before", "after")):
            doc = document(tok, i)
            path, folder = names("pier", i, CAP)
            src = json.loads(path.read_text())
            cards = results[v] = {}
            for m in MODES:
                r = src["outcomes"][m]
                w = verify(folder / m, r["sha256"]).read_bytes()
                labels = client.ask(w, [])["ids"]
                errors = np.flatnonzero(labels != doc.ids)
                assert len(doc.ids) - len(errors) == r["top1"]
                cards[m] = [
                    dict(
                        position=int(j),
                        actual=tok.id_to_token(int(doc.ids[j])),
                        prediction=tok.id_to_token(int(labels[j])),
                    )
                    for j in errors
                ]
                print(v, m, len(errors), cards[m][:2], flush=True)
    save_json(HERE / "pier-errors.json", results)


if __name__ == "__main__":
    main()
