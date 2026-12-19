"""Package original demonstration records without any source, answers or test corpus."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from pier_run import CAP, MODES
from qa_data import ROOT
from qa_inputs import files
from qa_isolate import assets
from qa_run import names

from common import digest, save_json, verify

MODULES = (
    "qa_head",
    "qa_flow",
    "qa_conditional",
    "qa_wire",
    "qa_rate",
    "qa_law",
    "qa_metrics",
    "read_pier",
)
DEFAULTS = ("inverse.npz", "regions.npz", "calibration.npz")
MODEL = {p.name: (p, sha, url) for p, sha, url in files() if not p.name.endswith("gz")}


def blob_files():
    for m in MODULES:
        yield m + ".py", (ROOT / f"{m}.py").read_bytes()
    yield "README.md", (ROOT / "PIER-DEMO.md").read_bytes()
    yield (
        "model.json",
        json.dumps(
            {k: dict(url=url, sha256=sha) for k, (_, sha, url) in MODEL.items()},
            sort_keys=True,
            indent=2,
        ).encode(),
    )
    for path in assets():
        if path.name in DEFAULTS:
            yield f"public/{path.name}", path.read_bytes()
    for i, version in enumerate(("before", "after")):
        path, folder = names("pier", i, CAP)
        case = json.loads(path.read_text())
        for method in MODES:
            w = verify(folder / method, case["outcomes"][method]["sha256"]).read_bytes()
            assert len(w) == CAP
            yield f"records/{version}-{method}.bin", w


def create():
    dest = ROOT / "pier-kit.zip"
    meta = []

    def emit(kit, path, data):
        info = zipfile.ZipInfo(path, date_time=(2026, 12, 19, 0, 0, 0))
        info.external_attr = 0o100644 << 16
        kit.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)

    with zipfile.ZipFile(dest, "w") as kit:
        for path, data in sorted(blob_files()):
            emit(kit, path, data)
            meta.append(f"{hashlib.sha256(data).hexdigest()}  {path}")
        emit(kit, "SHA256SUMS", ("\n".join(meta) + "\n").encode())
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        with zipfile.ZipFile(dest) as kit:
            assert kit.testzip() is None
            kit.extractall(path)
        # Reuse the already verified public files without downloading a second copy.
        for key, (source, sha, _) in MODEL.items():
            os.symlink(verify(source, sha).resolve(), path / "public" / key)
        code = 'import sys;sys.path.insert(0,".");import read_pier;read_pier.main()'

        def run(*args):
            return subprocess.check_output(
                [sys.executable, "-I", "-B", "-c", code, *args], cwd=path
            )

        print(run("--prepare").decode().strip(), flush=True)
        reference = json.loads((ROOT / "pier-results.json").read_text())
        results = {}
        for i, k in enumerate(("field", "once", "local", "stack", "iter16")):
            for v in ("before", "after"):
                q = reference[v][k][i]
                case = f"{v}-{k}"
                raw = json.loads(run(f"records/{case}.bin", q["question"], "--words", "48"))
                assert (
                    raw["predicted_answer"] == q["predicted"]
                    and raw["predicted_range"] == q["returned"]
                )
                assert raw["shape"] == [666, 384] and raw["packet_bytes"] == 2048
                results[case] = dict(
                    question=q["question"], guess=q["predicted"], positions=q["returned"]
                )
                print(case, q["predicted"], flush=True)
        new_question = "What color was the cloth wrapped around the atlas?"
        extra = {}
        for k in ("field", "once"):
            output = json.loads(run(f"records/before-{k}.bin", new_question, "--words", "112"))
            extra[k] = dict(
                predicted=output["predicted_answer"], positions=output["predicted_range"]
            )
        print("additional question", extra, flush=True)
    save_json(
        ROOT / "pier-kit.json",
        dict(
            files=len(meta),
            checks=results,
            new_question=new_question,
            extra=extra,
            bytes=dest.stat().st_size,
            sha256=digest(dest),
        ),
    )


if __name__ == "__main__":
    create()
