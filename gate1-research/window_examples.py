"""Grader for the first new cross-statement question of each type, collection zero."""

import json

from window_basis import frame
from window_data import ROOT, index, material
from window_isolate import worker
from window_score import PACKETS, STORE

from common import save_json, verify
from interpreter import answer
from machine import attributes, words


def main():
    data = index()
    h = frame()
    out = []
    record = json.loads((STORE / "00.json").read_text())
    with worker() as reader:
        for version in ("original", "edited"):
            lines, _, _, queries = material(data, 0, version)
            for name in ("ode", "stack"):
                k = record[version]["chosen"][name]
                p = verify(PACKETS / "00" / version / k, record[version]["results"][k]["sha256"])
                result = reader.request(p.read_bytes())
                f = attributes.typed(result["fields"])
                for q in queries[::64]:
                    a = answer(f, q.question, q.prefix)
                    print(version, k, q.question, q.prefix, a, flush=True)
                    out.append(
                        dict(
                            version=version,
                            method=k,
                            query=q.question,
                            prefix=q.prefix,
                            answer=a.answer,
                            rows=a.evidence,
                            target=q.answer,
                            support=q.support,
                            source=[lines[i] for i in q.support],
                            decoded=words.decode(result["slots"][list(a.evidence)], h),
                        )
                    )
    save_json(ROOT / "window-examples.json", out)


if __name__ == "__main__":
    main()
