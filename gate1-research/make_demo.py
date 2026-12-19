"""Build a minimal independent decoder using only checked packets and public assets."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from chains import generate
from factor_lab import BASE, ROOT
from window_isolate import assets as window_assets
from window_score import PACKETS, STORE

from common import verify
from innovation_run import location
from machine import assets
from phase_fit import prior


def files():
    for name in (
        "interpreter",
        "factor_code",
        "record",
        "spectral",
        "innovation",
        "phase_static",
        "machine/attributes",
        "machine/words",
        "machine/__init__",
    ):
        yield name + ".py", BASE / (name + ".py")
    for name in (
        "window_model",
        "window_head",
        "window_wire",
        "reserve_wire",
        "owner_code",
        "memory_code",
        "trellis",
        "ask",
    ):
        yield name + ".py", ROOT / (name + ".py")
    yield "README.md", ROOT / "DEMO.md"
    for name, src in (
        ("reader.npy", assets.head()),
        ("words.npz", assets.word_head()),
        ("period.npz", prior()),
        ("chain-prior.npz", ROOT / "tmp" / "chain-prior.npz"),
    ):
        if name == "chain-prior.npz":
            verify(src, json.loads((ROOT / "chain-assets.json").read_text())["model_sha"])
        yield f"public/{name}", src
    for src in window_assets():
        if src.name in ("net-ode.npz", "net-stack.npz", "prior.npz", "frame.npz"):
            yield "public/" + src.name, src
    with open("results/exception-outcomes.csv") as f:
        hashes = {(r["input"], r["method"]): r["sha256"] for r in csv.DictReader(f)}
    pilot = json.loads((ROOT / "pilot.json").read_text())
    for name, key in [("original", "structured"), ("edited", "edit42"), ("shuffled", "reordered")]:
        title = f"16-{key}-420"
        for m in ("ode", "linear", "direct"):
            packet = title + "-" + m
            yield (
                f"packets/{name}-factor-{m}.bin",
                verify(ROOT / "tmp" / "pilot" / packet, pilot[packet]["sha256"]),
            )
        for label, method in [("period", "period"), ("local-ode", "local_ode")]:
            yield (
                f"packets/{name}-{label}.bin",
                verify(location(title, method), hashes[title, method]),
            )
    for label, b, r in [("chains", 0, 0), ("broken", 1, 0), ("patched", 1, 1)]:
        for m in ("ode", "scan", "one"):
            source = ROOT / "tmp" / "chains" / f"565100-{b}-{r}-0-{m}.bin"
            log = json.loads((ROOT / "chains" / "565100.json").read_text())[f"{b}-{r}"][m]["0"]
            yield f"packets/{label}-{m}.bin", verify(source, log["sha256"])
    doc = json.loads((STORE / "00.json").read_text())
    for v in ("original", "edited"):
        for m in ("ode", "stack"):
            k = doc[v]["chosen"][m]
            prefix = "context" if v == "original" else "context-edit"
            yield (
                f"packets/{prefix}-{m}.bin",
                verify(PACKETS / "00" / v / k, doc[v]["results"][k]["sha256"]),
            )

    cache = PACKETS.parent
    meta = json.loads((ROOT / "reserve-train.json").read_text())
    yield "public/reserve.npz", verify(cache / "reserve.npz", meta["sha256"])
    old = json.loads((ROOT / "window-alias.json").read_text())["variants"]
    new = json.loads((ROOT / "reserve-alias.json").read_text())
    for i, room in enumerate(sorted(new)):
        for m in ("ode", "stack"):
            a = old[room]["methods"][m]["sha256"]
            b = new[room]["results"][m]["sha256"]
            yield f"packets/alias-{i}-{m}.bin", verify(cache / "alias" / f"{room}-{m}.bin", a)
            yield f"packets/reserve-{i}-{m}.bin", verify(cache / "reserved" / "alias" / room / m, b)


def put(kit, name, blob):
    meta = zipfile.ZipInfo(name, date_time=(2026, 12, 19, 0, 0, 0))
    meta.external_attr = 0o100644 << 16
    kit.writestr(meta, blob, compress_type=zipfile.ZIP_DEFLATED)


def create():
    dest = ROOT / "reader-kit.zip"
    sums = []
    with zipfile.ZipFile(dest, "w") as kit:
        for name, path in sorted(files()):
            blob = Path(path).read_bytes()
            if name.startswith("packets/"):
                assert len(blob) == 2048
            sums.append(f"{hashlib.sha256(blob).hexdigest()}  {name}")
            put(kit, name, blob)
        put(kit, "SHA256SUMS", ("\n".join(sums) + "\n").encode())
    with tempfile.TemporaryDirectory() as work:
        with zipfile.ZipFile(dest) as kit:
            kit.extractall(work)

        def run(name, q, prefix=None, row=None):
            code = 'import sys;sys.path.insert(0,".");import ask;ask.main()'
            cmd = [sys.executable, "-I", "-B", "-c", code, f"packets/{name}.bin", q]
            if prefix is not None:
                cmd += ["--prefix", str(prefix)]
            if row is not None:
                cmd += ["--row", str(row)]
            return json.loads(subprocess.check_output(cmd, cwd=work))

        def sand(label, n, r):
            return run(label, "Is Sandra in the hallway?", n, r)

        for label, n, r in [("original", 45, 41), ("edited", 45, 41), ("shuffled", 720, 716)]:
            for m in ("local-ode", "period", "factor-ode", "factor-linear"):
                a = sand(label + "-" + m, n, r)
                print(label, m, a["answer"], a["evidence"], a["decoded"][-1]["predicted_text"])
                if m.startswith("factor"):
                    assert a["answer"] == ("no" if label == "edited" else "yes") and a[
                        "evidence"
                    ] == [r]
        for name in ("chains", "broken", "patched"):
            for q in ("Who gave the apple?", "Who received the milk?"):
                a = run(name + "-ode", q)
                assert a["decoded"] == run(name + "-scan", q)["decoded"]
                print(name, q, a["answer"])
        target = generate(565100, 0, True)[1][0]
        assert target.prefix == 19 and target.question == "Who gave the apple?"
        for m in ("ode", "scan"):
            wrong = run("broken-" + m, target.question, target.prefix)
            good = run("patched-" + m, target.question, target.prefix)
            assert wrong["answer"] != target.answer and good["answer"] == target.answer
            print("paid patch", m, wrong["answer"], good["answer"])
        for x in json.loads((ROOT / "window-examples.json").read_text()):
            method = x["method"].split("_")[0]
            key = "context" if x["version"] == "original" else "context-edit"
            ans = run(key + "-" + method, x["query"], x["prefix"])
            assert ans["answer"] == x["target"] and ans["evidence"] == x["support"]
            print(key, method, x["query"], ans["answer"], ans["evidence"])
        question = "Is Daniel in the garden?"
        for m in ("ode", "stack"):
            old = {
                hashlib.sha256((Path(work) / f"packets/alias-{i}-{m}.bin").read_bytes()).hexdigest()
                for i in range(6)
            }
            assert len(old) == 1
            base = run("alias-0-" + m, question, 3934, 3933)
            assert base["packet_sha"] in old
            rows = json.loads((ROOT / "reserve-alias.json").read_text())
            for i, room in enumerate(sorted(rows)):
                result = run(f"reserve-{i}-{m}", question, 3934, 3933)
                assert result["answer"] == rows[room]["expected"]
                assert result["evidence"] == [3933]
                assert result["decoded"][0]["fact"]["room"] == room
            print("alias", m, base["answer"], "checked six independent repairs")
    print("verified kit", len(sums), dest.stat().st_size)


if __name__ == "__main__":
    create()
