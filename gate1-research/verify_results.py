"""Audit the sealed numeric evidence without repeating any fit or using a question as input."""

import csv
import hashlib
import json
import zipfile
from collections import Counter
from fractions import Fraction

from certificate import exact_check, matrix
from factor_lab import ROOT

from common import digest, save_json

TMP = ROOT / "tmp"


def get(name):
    return json.loads((ROOT / name).read_text())


def csv_rows(name):
    with open(ROOT / name) as f:
        return list(csv.DictReader(f))


def cases():
    for k, r in get("pilot.json").items():
        yield "pilot", TMP / "pilot" / k, 2048, r["sha256"]
    for directory, stage in [
        ("held", "packets"),
        ("style", "style"),
        ("completion", "completion"),
        ("exchange", "exchange"),
    ]:
        for src in sorted((ROOT / directory).glob("*.json")):
            sample = get(src)
            if directory in ("completion", "exchange"):
                for order, d in sample.items():
                    for method, r in d["outcomes"].items():
                        if "sha256" in r:
                            yield (
                                directory,
                                TMP / stage / f"{src.stem}-{order}-420" / method,
                                2048,
                                r["sha256"],
                            )
            else:
                for method, r in sample.items():
                    if "sha256" not in r:
                        continue
                    path = (
                        TMP / stage / src.stem / method
                        if directory == "held"
                        else TMP / stage / f"{src.stem}-{method}.bin"
                    )
                    group = (
                        "style_pilot" if directory == "style" and src.stem == "16" else directory
                    )
                    yield group, path, 2048, r["sha256"]
    for src in sorted((ROOT / "chains").glob("*.json")):
        for record, d in get(src).items():
            for method, r in d.items():
                for j in (0, 1):
                    yield (
                        "chains",
                        TMP / "chains" / f"{src.stem}-{record}-{j}-{method}.bin",
                        2048,
                        r[str(j)]["sha256"],
                    )
    for r in csv_rows("context-scores.csv"):
        key = f"test-{r['task']}-{r['profile']}-{r['method']}.bin"
        yield "context", TMP / "context" / key, int(r["cap"]), r["sha256"]
    for r in csv_rows("owner.csv"):
        yield "ownership", TMP / f"{r['task']}-{r['method']}.owner", int(r["cap"]), r["packet_sha"]
    for r in csv_rows("trellis.csv"):
        path = TMP / f"{r['task']}-{r['method']}-{int(r['objective'] == 'state')}.trellis"
        yield "trellis", path, int(r["cap"]), r["sha256"]
    for b in ("alice", "oz"):
        for r in csv_rows(f"natural-{b}.csv"):
            if r["wire_sha"]:
                yield (
                    "natural",
                    TMP / "natural" / f"{b}-{r['method']}.bin",
                    int(r["cap"]),
                    r["wire_sha"],
                )
    home = TMP / "books" / "tmp"
    for src in sorted((home / "records").glob("*.vde")):
        info = json.loads((home / "history" / (src.stem + ".json")).read_text())
        yield "books", src, int(src.stem.split("-")[2]), info["sha256"]
    for r in csv_rows("matching-times.csv"):
        yield (
            "matching",
            TMP / "matching" / f"{r['book']}-{r['method']}.bin",
            int(r["cap"]),
            r["sha256"],
        )
    for src in sorted((TMP / "attention").glob("*.bin")):
        # The asymmetric comparator has CRC-protected packets but the early timing table lacks a packet hash.
        import numpy as np
        from kv_code import solve

        pred = solve(src.read_bytes(), np.zeros((1, 12, 32)))
        assert np.isfinite(pred).all()
        yield "attention", src, 32768, None
    for stage in ("prose", "aligned"):
        folder = TMP / "prose" if stage == "prose" else TMP / "aligned" / "packets"
        for src in sorted((ROOT / stage).glob("*.json")):
            for m, record in get(src)["rows"].items():
                for v in ("original", "edited"):
                    if not record[v].get("wire_sha"):
                        continue
                    yield stage, folder / f"{src.stem}-{v}-{m}.bin", 2048, record[v]["wire_sha"]
    for src in sorted((ROOT / "window").glob("*.json")):
        for v, obj in get(src).items():
            for m, r in obj["results"].items():
                if "sha256" in r:
                    yield "window", TMP / "window" / "packets" / src.stem / v / m, 2048, r["sha256"]

    w = TMP / "window"
    for room, row in get("window-alias.json")["variants"].items():
        for m, r in row["methods"].items():
            yield "alias", w / "alias" / f"{room}-{m}.bin", 2048, r["sha256"]
    for room, row in get("reserve-alias.json").items():
        for m, r in row["results"].items():
            yield "reserve_alias", w / "reserved" / "alias" / room / m, 2048, r["sha256"]
    for src in [ROOT / "reserve-dev.json", *sorted((ROOT / "reserve").glob("*.json"))]:
        j = "dev" if src.stem == "reserve-dev" else str(int(src.stem))
        for v, obj in get(src).items():
            for m, r in obj["results"].items():
                if "sha256" in r:
                    yield (
                        "reserve_" + ("dev" if j == "dev" else "seen"),
                        w / "reserved" / j / v / m,
                        2048,
                        r["sha256"],
                    )

    for src in sorted((ROOT / "qa-dev").glob("*.json")):
        row = get(src)
        for method, case in row["outcomes"].items():
            path = TMP / "qa" / "packets" / "dev" / src.stem / method
            yield "qa_dev", path, row["cap"], case["sha256"]


def inventory():
    seen = {}
    groups = Counter()
    for stage, path, cap, sha in cases():
        key = path.relative_to(ROOT).as_posix()
        assert key not in seen and path.stat().st_size == cap, (key, cap)
        value = digest(path)
        assert not sha or value == sha, (key, sha, value)
        seen[key] = dict(bytes=cap, sha256=value, group=stage, original_hash=bool(sha))
        groups[stage] += 1
    print(dict(groups))
    return seen, groups


def original():
    with open("results/particle-comparisons.csv") as f:
        early = list(csv.DictReader(f))
    later = csv_rows("books/full-comparisons.csv")
    totals = []
    for group, n in [(early, 14), (later, 4)]:
        main = [r for r in group if int(r["principal"])]
        assert len(main) == n
        totals.append(sum(int(r["pass"]) for r in main))
    return [sum(totals), 18]


def verify_kit(path):
    with zipfile.ZipFile(path) as kit:
        assert kit.testzip() is None
        files = kit.read("SHA256SUMS").decode().splitlines()
        for row in files:
            value, key = row.split("  ", 1)
            assert hashlib.sha256(kit.read(key)).hexdigest() == value
        assert len(files) == len(kit.namelist()) - 1
    return dict(files=len(files), size=path.stat().st_size, sha256=digest(path))


def main():
    seen, groups = inventory()
    counts = {
        "pilot": 15,
        "held": 1264,
        "style": 64,
        "style_pilot": 4,
        "exchange": 448,
        "completion": 880,
        "chains": 1024,
        "context": 36,
        "ownership": 9,
        "trellis": 10,
        "attention": 12,
        "matching": 16,
        "natural": 24,
        "books": 42,
        "prose": 1040,
        "aligned": 1536,
        "window": 1344,
        "alias": 30,
        "reserve_alias": 30,
        "reserve_dev": 16,
        "reserve_seen": 384,
        "qa_dev": 39,
    }
    assert groups == counts, (groups, counts)
    checks = {"nonlocal": original()}
    for path, num in [
        ("contrasts.csv", 13),
        ("exchange-comparisons.csv", 10),
        ("completion-comparisons.csv", 24),
        ("window-comparisons.csv", 9),
        ("reserve-comparisons.csv", 9),
    ]:
        primary = [r for r in csv_rows(path) if int(r["primary"])]
        assert len(primary) == num
        checks[path] = [sum(int(r.get("passed", r.get("passes"))) for r in primary), num]
    x, cols, sha = matrix()
    witness = get("certificate.json")
    assert witness["packet"] == sha and cols.tolist() == witness["columns"]
    exact_check(x, list(map(Fraction, witness["weights"])))
    from window_report import validate

    validate([get(f"window/{i:02}.json") for i in range(24)])
    assert get("chain-audit.json")["checked"] == groups["chains"]
    from qa_run import PROBES, lock, names, verify_case

    assert (ROOT / "qa-lock.json").exists()
    frozen = lock()
    for i, cap in PROBES:
        f, folder = names("dev", i, cap)
        verify_case(get(f), folder)
    result = dict(
        qa_lock=frozen,
        packets=len(seen),
        groups=dict(groups),
        bytes=sum(r["bytes"] for r in seen.values()),
        kit=verify_kit(ROOT / "reader-kit.zip"),
        certificate=x.shape,
        checks=checks,
        contemporaneous=sum(int(r["original_hash"]) for r in seen.values()),
    )
    save_json(ROOT / "packet-hashes.json", seen)
    save_json(ROOT / "verification.json", result)
    print(result)


if __name__ == "__main__":
    main()
