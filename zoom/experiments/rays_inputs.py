"""Bind sources and measured projection work to frozen identifiers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.data import ROOT
from src.edge_data import digest
from src.rays_data import FOLDER, VOLUMES, archive, queries, source, verify_roster
from src.tangent_data import PREVIOUS, path

from .common import write


def main():
    FOLDER.mkdir(exist_ok=True, parents=True)
    roster = verify_roster()
    rows = []

    def record(label, p):
        rows.append(dict(name=label, bytes=p.stat().st_size, sha256=digest(p)))

    for i in VOLUMES:
        f = source(i)
        obj = json.loads(f.read_bytes())
        if (
            len(obj["docs"]) != int(roster[i]["paragraphs"])
            or len(obj["questions"]) != int(roster[i]["questions"])
            or sum(len(doc.split()) for doc in obj["docs"]) != int(roster[i]["words"])
        ):
            raise ValueError(f"Unexpected document {i}")
        record(f.name, f)
    for name in ("wild", "glass"):
        record(name + "-q.npy", path(name, "q"))
    for name in ("src/encoder.py", "tmp/minilm/model.safetensors", "tmp/minilm/tokenizer.json"):
        record(Path(name).name, PREVIOUS / name)
    python = sys.argv[1] if len(sys.argv) > 1 else PREVIOUS / ".venv" / "bin" / "python"
    code = ROOT / "experiments" / "rays_encode.py"
    subprocess.run(
        [python, "-B", code, PREVIOUS, source(VOLUMES[0]).parent, FOLDER, *map(str, VOLUMES)],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
        check=True,
    )
    totals = []
    for i in VOLUMES:
        for tag in ("k", "v", "means", "queries"):
            f = archive(i, tag)
            record(f.name, f)
        with np.load(archive(i, "means")) as data:
            ptr = data["ptr"]
            check = np.average(data["paragraphs"], axis=0, weights=np.diff(ptr))
            np.testing.assert_allclose(check, data["book"], atol=1.0e-10)
            meta = json.loads((FOLDER / f"{i}-ready.json").read_text())
            if meta["docs_tokens"] != ptr[-1] or len(ptr) != meta["docs"] + 1:
                raise ArithmeticError("Inconsistent lengths")
            totals.append(meta)
    q = queries()
    print("queries", len(q.owner), len(q.q), flush=True)
    write("rays_inputs", rows)
    write("rays_encoding", totals)


if __name__ == "__main__":
    main()
