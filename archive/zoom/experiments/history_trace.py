"""Trace explicit solver and checkpoint links across the immutable application releases."""

import csv
import hashlib
import io
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "zoom" / "results"
BEGIN = "c996747733c3cf9f07eb02856149c6ac4b694a26"
END = "f858f20061622b4fa6a3a5e4931919fa1d66fb64"
PRIOR = "5aedb0e751ae4bb97573804e7c54271d5ee74b4b"
MODEL = "77dd496ecebe567246af4d5c5cd904eb7423a704"
PATHS = (
    "bookfield/src/attention_flow.py",
    "bookfield/src/field.py",
    "bookfield/output/gate.npz",
    "bookfield/output/operator.npz",
)
CHECK = "zoom/experiments/response_tables.py"
PREFIX = ("zoom/src/", "zoom/experiments/", "zoom/native/")
MARKERS = {
    "project": rb"\bbookfield\b",
    "archive": rb"-responses\.npz",
    "attention_flow": rb"attention_flow",
    "ddim": rb"\bddim\b",
    "attention_weights": rb"gate\.npz",
    "operator_weights": rb"operator\.npz",
    "book_module": rb"bookfield[./]src",
    "old_solver": rb"from\s+src\.field\b|import\s+src\.field\b",
}
KEY = {k: re.compile(p, re.I) for k, p in MARKERS.items()}


def check(condition, *args):
    if not condition:
        raise ValueError(args or "Release integrity failure")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *list(args)])


def history():
    dates = git("log", "--first-parent", "--reverse", "--format=%H %cI", BEGIN + "^.." + END)
    items = [s.split(" ") for s in dates.decode("ascii").splitlines()]
    check(
        len(items) == 26 and items[0][0] == BEGIN and items[-2][0] == PRIOR and items[-1][0] == END
    )
    return items


def snapshot(rev):
    raw = git("ls-tree", "-r", "-z", "--full-tree", rev, "--", "zoom")
    paths = {}
    for line in raw.split(b"\x00")[:-1]:
        detail, name = line.split(b"\t", 1)
        _, kind, ident = detail.decode("ascii").split()
        check(kind == "blob" and name.startswith(b"zoom/"))
        paths[name.decode("utf8")] = ident
    return paths


def trace(body):
    return {
        k: tuple(i for i, s in enumerate(body.splitlines(), 1) if r.search(s))
        for k, r in KEY.items()
    }


def files(identifiers):
    """Stream distinct historical blobs from git without checking out any release."""
    cmd = ["git", "-C", str(ROOT), "cat-file", "--batch"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        for ident in identifiers:
            p.stdin.write(ident.encode("ascii") + b"\n")
            p.stdin.flush()
            claimed, kind, length = p.stdout.readline().split()
            check(claimed.decode() == ident and kind == b"blob")
            body = p.stdout.read(int(length))
            check(len(body) == int(length) and p.stdout.read(1) == b"\n")
            check(hashlib.sha1(b"blob " + length + b"\0" + body).hexdigest() == ident)
            yield ident, trace(body)
        p.stdin.close()
        check(p.wait() == 0)


def inspect(tree, cache, original):
    copies = sorted(p for p, b in tree.items() if b in original)
    code = {p: i for p, i in tree.items() if p.startswith(PREFIX)}
    reports = [p for p in tree if p.startswith("zoom/evidence/") and p.endswith(".md")]
    new = sorted(set(code.values()) - cache.keys())
    cache.update(files(new))
    entries = []
    counts = dict.fromkeys(MARKERS, 0)
    for p, i in sorted(code.items()):
        for marker, lines in cache[i].items():
            if lines:
                counts[marker] += 1
                entries.append((p, i, marker, " ".join(str(a) for a in lines)))
    for path in copies:
        entries.append((path, tree[path], "exact_copy", original[tree[path]]))
    return dict(
        tracked=len(tree),
        implementation=len(code),
        reports=len(reports),
        copies=len(copies),
        **counts,
    ), entries


def positive():
    for path in (*PATHS[:2], "bookfield/experiments/all_heads.py", CHECK):
        if path == CHECK:
            body = (ROOT / path).read_bytes()
            ref = "four_book_transfer"
        else:
            body = git("show", MODEL + ":" + path)
            ref = MODEL
        hits = {k: len(v) for k, v in trace(body).items()}
        check(sum(hits.values()) > 0, path)
        yield dict(source=ref, path=path, sha256=hashlib.sha256(body).hexdigest(), **hits)


def publish(rows, key, act):
    out = RESULTS / f"history_trace_{key}.csv"
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode()
    if act == "export" and not out.exists():
        with out.open("xb") as f:
            f.write(data)
    check(out.read_bytes() == data, key)


def run(act):
    check(act in ("export", "verify"))
    targets = {git("rev-parse", MODEL + ":" + p).decode().strip(): p for p in PATHS}
    check(len(targets) == 4)
    cache, refs = {}, {}
    checkpoints = []
    for n, (rev, date) in enumerate(history(), 1):
        tree = snapshot(rev)
        counts, matches = inspect(tree, cache, targets)
        for key in matches:
            refs.setdefault(key, []).append(n)
        checkpoints.append(
            dict(
                release=n,
                commit=rev,
                local_time=date,
                zoom=git("rev-parse", rev + ":zoom").decode().strip(),
                distinct_versions=len(cache),
                **counts,
            )
        )
        print(
            act, n, rev[:7], counts["implementation"], counts["reports"], len(matches), flush=True
        )
    records = [
        dict(path=p, blob=i, marker=k, lines=lines, releases=" ".join(map(str, indices)))
        for (p, i, k, lines), indices in sorted(refs.items())
    ]
    for key, rows in (
        ("timeline", checkpoints),
        ("references", records),
        ("checks", list(positive())),
    ):
        publish(rows, key, act)


if __name__ == "__main__":
    run(sys.argv[1])
