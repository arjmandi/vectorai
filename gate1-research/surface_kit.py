"""Package the cased example, verify contents and rehearse a prediction in isolation."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from surface_demo import TEMP
from surface_fit import MODEL, ROOT, WEIGHTS
from surface_inputs import URL
from surface_isolate import assets

from common import digest, save_json, verify

MODULES = (
    "qa_head",
    "qa_flow",
    "qa_rate",
    "qa_metrics",
    "qa_wire",
    "surface_public",
    "surface_wire",
    "surface_field",
    "surface_map",
    "surface_grade",
    "surface_reader",
    "read_surface",
)


def kit_files(records):
    for name in MODULES:
        yield name + ".py", (ROOT / f"{name}.py").read_bytes()
    yield (
        "model.json",
        json.dumps(
            {k: dict(url=URL + k, sha256=v) for k, v in WEIGHTS.items()}, indent=2, sort_keys=True
        ).encode(),
    )
    yield "README.md", (ROOT / "SURFACE-DEMO.md").read_bytes()
    for path in assets():
        if path.name in ("inverse.npz", "regions.npz"):
            yield "public/" + path.name, path.read_bytes()
    for version, entry in records.items():
        for cap, scores in entry["rates"].items():
            for method, r in scores.items():
                filename = f"{version}-{cap}-{method}"
                w = verify(TEMP / filename, r["sha256"]).read_bytes()
                assert len(w) == int(cap)
                yield "records/" + filename + ".bin", w


def main():
    records = json.loads((ROOT / "surface-demo.json").read_text())
    target = ROOT / "surface-kit.zip"
    tmp = target.with_suffix(".zip.part")
    sums = []
    with zipfile.ZipFile(tmp, "w") as archive:

        def add(name, data):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 19, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)

        for name, data in sorted(kit_files(records)):
            add(name, data)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        add("SHA256SUMS", ("\n".join(sums) + "\n").encode())
    results = {}
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        with zipfile.ZipFile(tmp) as archive:
            assert archive.testzip() is None
            archive.extractall(root)
        for k, value in WEIGHTS.items():
            os.symlink(verify(MODEL / k, value).resolve(), root / "public" / k)
        entry = 'import sys;sys.path.insert(0,".");import read_surface;read_surface.main()'

        def run(*args):
            return subprocess.check_output(
                [sys.executable, "-I", "-B", "-c", entry, *args], cwd=root
            )

        print(run("--prepare").decode().strip(), flush=True)
        for version, cap, method, q, size, which in [
            ("before", 2048, "field", "Who received the brass key?", 48, 1),
            ("after", 2048, "field", "Who received the brass key?", 112, 1),
            ("before", 2048, "row", "Who received the brass key?", 224, 1),
            ("before", 1280, "field", "Which gate did the inspector not open?", 48, 3),
            ("before", 1280, "row", "Which gate did the inspector not open?", 48, 3),
            ("after", 2048, "bp", "What color was the cloth wrapped around the atlas?", 48, None),
        ]:
            fn = f"{version}-{cap}-{method}"
            res = json.loads(run(f"records/{fn}.bin", q, "--words", str(size)))
            assert len(res.pop("window").split()) == size
            if which is not None:
                saved = records[version]["rates"][str(cap)][method]["trace"][which]
                assert (
                    saved["answer"].strip() == res["prediction"] and saved["range"] == res["range"]
                )
            results[fn] = dict(**res, words=size)
            print(fn, res["prediction"], res["range"], flush=True)
    tmp.replace(target)
    save_json(
        ROOT / "surface-kit.json",
        dict(files=len(sums), sha256=digest(target), bytes=target.stat().st_size, checks=results),
    )


if __name__ == "__main__":
    main()
