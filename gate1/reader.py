"""Independent entry point. Copy only this, record.py, interpreter.py and declared inputs."""

import json
import sys
from pathlib import Path

import numpy as np
from interpreter import answer, decode
from record import Payload, restore


def main():
    wire = Path("record.vde").read_bytes()
    mode = sys.argv[1]
    spec = Payload(wire).spec
    base = {"reader.py", "record.py", "interpreter.py", "record.vde"}
    if spec.groups == 12:
        allowed = base | {"query.npy"}
    else:
        allowed = base | {"decoder.npy", "requests.json"}
        if spec.kind == "shared":
            allowed.add("public.npy")
    if set(p.name for p in Path.cwd().iterdir()) != allowed:
        raise ValueError("Unexpected reader inputs")
    if spec.groups == 12:
        q = np.load("query.npy", allow_pickle=False)
        z = np.concatenate(
            [restore(wire, q[s : s + 256], mode=mode) for s in range(0, len(q), 256)]
        )
        answers = []
    else:
        reader = np.load("decoder.npy", allow_pickle=False)
        dictionary = None
        if spec.kind == "shared":
            dictionary = np.load("public.npy", allow_pickle=False).astype(np.float64)
        z = restore(wire, dictionary=dictionary, mode=mode)[0]
        facts = decode(z, reader)
        pairs = json.loads(Path("requests.json").read_text())
        answers = [answer(facts, q, count) for (q, count) in pairs]
    if not np.all(np.isfinite(z)):
        raise ArithmeticError("Non-finite endpoint")
    np.savez(
        sys.stdout.buffer, z=z, answers=json.dumps(answers), inputs=json.dumps(sorted(allowed))
    )


if __name__ == "__main__":
    main()
