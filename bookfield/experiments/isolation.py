"""Reproduce the two value channels in an empty directory containing only their declared inputs."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .common import BOOKS, OUT, RESULTS, ROOT, TMP, dump, token

# This short program runs without the experimental package or the original data directory.
CHILD = """
from src.reader import Reader
from src.tokenflow import lexical_read
import torch
import json
import numpy as np
import sys
from pathlib import Path
torch.set_num_threads(4)
book,mode=sys.argv[1:3]
reader=Reader(book,mode)
rows=reader.decode(list(range(len(reader.leaf.code))))
questions=np.load(f'output/{book}-queries.npy')
m,z=reader.score(questions)
top=np.argsort(-z,axis=1,kind='stable')[:,:3]
print(json.dumps(dict(rows=rows,top3=top.tolist()),ensure_ascii=False))
"""


def main():
    report = []
    for mode in ("latent", "lexical"):
        for b in BOOKS:
            with tempfile.TemporaryDirectory() as loc:
                loc = Path(loc)
                (loc / "src").mkdir()
                (loc / "output").mkdir()
                for name in ["__init__", "reader", "memory", "field", "tokenflow", "values"]:
                    shutil.copy(ROOT / "src" / f"{name}.py", loc / "src")
                assets = [
                    f"{b}-1.npz",
                    f"{b}-{mode}.npz",
                    f"{b}-queries.npy",
                    "tokenizer.json",
                    "operator.npz",
                ]
                assets += ["probe.npy", "dictionary.npy"] if mode == "latent" else ["lexicon.npy"]
                for filename in assets:
                    shutil.copy(OUT / filename, loc / "output")
                text = subprocess.check_output(
                    [sys.executable, "-c", CHILD, b, mode],
                    cwd=loc,
                    text=True,
                    env={"PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "4"},
                )
                got = json.loads(text)
                reference = json.loads((RESULTS / "questions.json").read_text())[b]
                assert got["top3"] == [r["top"] for r in reference]
                assert len(got["rows"]) == len(np.load(OUT / f"{b}-1.npz")["chapter"])
                (TMP / f"{b}-{mode}-rows.json").write_text(
                    json.dumps(got["rows"], ensure_ascii=False)
                )
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
                ids = token(b, "ids") if mode == "lexical" else np.load(TMP / f"{b}-estimated.npy")
                pos = 0
                perfect = 0
                truth = token(b, "ids")
                lengths = []
                for a in got["rows"]:
                    end = pos + a["tokens"]
                    assert a["text"] == tok.decode(ids[pos:end].tolist(), skip_special_tokens=False)
                    perfect += int(np.array_equal(ids[pos:end], truth[pos:end]))
                    lengths.append(a["tokens"])
                    pos = end
                assert len(ids) == pos
                report.append(
                    dict(
                        book=b,
                        channel=mode,
                        assets=assets,
                        questions=len(reference),
                        passages=len(lengths),
                        exact_passages=perfect,
                        total=pos,
                        correct=int(sum(ids == truth)),
                        bytes=sum((OUT / f).stat().st_size for f in assets),
                    )
                )
                print(report[-1], flush=True)
    dump("isolation", report)


if __name__ == "__main__":
    main()
