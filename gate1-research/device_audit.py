"""Cross-machine development replicas. Compare bytes, estimates, wording and traces."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locations(name):
    if name == "scope":
        return ("00-448", "00-512"), Path("tmp/surface/scope-packets/dev"), 34
    if name == "qa":
        return ("000-2048", "014-1536", "005-1280"), Path("tmp/qa/packets/dev"), 13
    raise ValueError("Invalid protocol")


def audit(path, replica, packets, kind):
    a, b = [json.loads(f.read_text()) for f in (path, replica)]
    versions = ("",) if kind == "qa" else ("original", "anchors", "markers", "both")
    if (
        a["scope"] != "dev"
        or b["scope"] != "dev"
        or (a["i"], a["cap"], a["group"]) != (b["i"], b["cap"], b["group"])
    ):
        raise ValueError("Mismatched development sources")
    logs = ("trace",) if kind == "qa" else ("binding", "neural")
    rows = []
    for v in versions:
        x, y = [r["sides"][v] if v else r for r in (a, b)]
        if x["uid"] != y["uid"] or x["outcomes"].keys() != y["outcomes"].keys():
            raise ValueError("Wrong method or source")
        for key, p in x["outcomes"].items():
            q = y["outcomes"][key]
            f = packets / v / key
            if f.stat().st_size != a["cap"] or sha(f) != q["sha256"]:
                raise ValueError("Invalid physical packet")
            rows.append(
                dict(
                    file=path.name,
                    side=v,
                    method=key,
                    target=x["target"] == y["target"],
                    selection=x["selected"] == y["selected"],
                    packet=p["sha256"] == q["sha256"],
                    sse=p["sse"] == q["sse"],
                    teacher=all(x["teacher"][k] == y["teacher"][k] for k in logs),
                    answer=all(p[k] == q[k] for k in logs),
                    words=(
                        p["lexical_digest"] == q["lexical_digest"]
                        if kind == "scope"
                        else p["top1"] == q["top1"]
                    ),
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("replica", type=Path)
    parser.add_argument("study", choices=("scope", "qa"))
    a = parser.parse_args()
    keys, base, arms = locations(a.study)
    name = a.study + "-lock.json"
    old, new = (place / name for place in (a.reference, a.replica))
    if sha(old) != sha(new):
        raise ValueError("Changed protocol")
    for f, h in json.loads(new.read_text())["files"].items():
        if sha(a.replica / f) != h or sha(a.reference / f) != h:
            raise ValueError("Frozen dependency changed")
    rows = []
    inputs = {}
    for key in keys:
        rel = Path(a.study + "-dev") / (key + ".json")
        inputs[key] = sha(a.reference / rel)
        rows += audit(a.reference / rel, a.replica / rel, a.replica / base / key, a.study)
    if len(rows) != arms * len(keys) * (4 if a.study == "scope" else 1):
        raise ValueError("Unexpected count")
    counts = {
        k: sum(r[k] for r in rows)
        for k in ("target", "selection", "packet", "sse", "teacher", "answer", "words")
    }
    out = dict(protocol=sha(old), reference=inputs, n=len(rows), same=counts, cases=rows)
    receipt = a.replica / ("device-" + a.study + ".json")
    receipt.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(receipt.name, sha(receipt), len(rows), counts, flush=True)
    if min(counts.values()) != len(rows):
        raise ValueError("Device disagreement")


if __name__ == "__main__":
    main()
