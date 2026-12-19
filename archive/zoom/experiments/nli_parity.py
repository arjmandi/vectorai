"""Check the classifier on the same variable-length batch as Hugging Face Torch."""

import sys
import time

import mlx.core as mx
import numpy as np

from src.entailment import ROOT, Entailment

from .common import write


def parity(device="gpu"):
    if device == "cpu":
        mx.set_default_device(mx.cpu)
    v = np.load(ROOT / "example.npz")
    labels = v["logits"]
    ids = v["ids"].astype("i")
    mask = v["mask"].astype(bool)
    result = []
    for dtype in (mx.float32, mx.float16):
        t = time.perf_counter()
        net = Entailment(dtype)
        y = net.logits(ids, mask)
        z = net.run([row[m] for row, m in zip(ids, mask, strict=True)])
        for label, s in [("padded", y), ("compressed", z)]:
            rec = dict(
                mode=label,
                dtype=str(dtype),
                device=device,
                n=len(ids),
                tokens=int(mask.sum()),
                worst=abs(labels - s).max(),
                mean=abs(labels - s).mean(),
                changed=int((labels.argmax(1) != s.argmax(1)).sum()),
                seconds=time.perf_counter() - t,
            )
            result.append(rec)
            print(rec, flush=True)
            assert rec["changed"] == 0 and rec["worst"] < (0.001 if dtype == mx.float32 else 0.20)
        del net
        mx.clear_cache()
    write("nli_parity_" + device, result)


if __name__ == "__main__":
    parity(sys.argv[1] if len(sys.argv) > 1 else "gpu")
