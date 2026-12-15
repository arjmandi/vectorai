"""Bind the 2026-12-13 study and regenerate the exact per-token question queries."""

import os
import subprocess
import sys
from pathlib import Path

from src.edge_data import digest
from src.tangent_data import BOOKS, DIMS, FOLDER, PREVIOUS, path, projection, questions

from .common import write

PROBES = """
import sys
from pathlib import Path
import numpy as np
import torch
from src.encoder import Encoder
from experiments.common import labels
torch.set_num_threads(1)
encoder=Encoder()
for b in ("alice","oz"):
    texts=[r["question"] for r in labels(b)]
    _,f=encoder.features(texts,True)
    n=[len(encoder.tok.encode(t,add_special_tokens=False)) for t in texts]
    ptr=np.r_[0,np.cumsum(n)]
    if not (len(texts)==36 and ptr[-1]==len(f["q"])):
        raise ArithmeticError("Wrong question tokens")
    np.savez(Path(sys.argv[1])/(b+"-probes.npz"),ptr=ptr,q=f["q"],hidden=f["hidden"])
    print(b,len(n),ptr[-1],flush=True)
"""


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    records = []

    def add(name, p):
        records.append(dict(name=name, bytes=p.stat().st_size, sha256=digest(p)))

    for b in DIMS:
        for which in ("q", "k", "v", "hidden") if b in BOOKS else ("q",):
            projection(b, which)
            add(f"{b}-{which}", path(b, which))
        if b in BOOKS:
            for leaf in ("responses", "exact"):
                add(f"{b}-{leaf}", PREVIOUS / "output" / f"{b}-{leaf}.npz")
    for item in ("data/questions.tsv", "src/encoder.py", "tmp/minilm/model.safetensors"):
        add(Path(item).name, PREVIOUS / item)
    interpreter = sys.argv[1] if len(sys.argv) > 1 else PREVIOUS / ".venv" / "bin" / "python"
    subprocess.run(
        [interpreter, "-B", "-c", PROBES, str(FOLDER)],
        cwd=PREVIOUS,
        check=True,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
    )
    for b in BOOKS:
        add(f"{b}-probes", FOLDER / f"{b}-probes.npz")
    data = questions()
    print("inventory", len(data.books), len(data.q), len(records))
    write("tangent_inputs", records)


if __name__ == "__main__":
    main()
