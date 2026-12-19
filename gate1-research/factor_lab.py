"""One independent write per call. Readers receive only public files and a packet."""

import hashlib
import resource
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter as clock

import numpy as np

import factor_code as fc
import factor_fit as ff
import spectral as law
from innovation_fit import estimate_risk
from machine import assets
from machine.isolate import Client
from phase_isolate import FILES

ROOT = Path(__file__).resolve().parent
BASE = Path(fc.__file__).resolve().parent
CAP = 2048


def heads():
    with np.load(assets.word_head()) as data:
        return np.load(assets.head()), dict(data)


@contextmanager
def isolated(module, prior=None):
    with tempfile.TemporaryDirectory(prefix="va-independent-") as work:
        root = Path(work)
        (root / "machine").mkdir()
        for mod in (*FILES, "factor_code", "innovation"):
            shutil.copyfile(BASE / (mod + ".py"), root / (mod + ".py"))
        # Add process high water mark to the response without exposing reader state.
        reader = root / "phase_read.py"
        reader.write_text(
            "import resource\n"
            + reader.read_text().replace(
                "np.savez(block, z=z,",
                "np.savez(block, reader_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, z=z,",
            )
        )
        if module not in ("factor_code", "innovation"):
            shutil.copyfile(ROOT / (module + ".py"), root / (module + ".py"))
        if module in ("style_code", "completion_code"):
            shutil.copyfile(ROOT / "scene_codec.py", root / "scene_codec.py")
        if module in ("owner_code", "trellis"):
            shutil.copyfile(ROOT / "memory_code.py", root / "memory_code.py")
        if module == "trellis":
            shutil.copyfile(ROOT / "owner_code.py", root / "owner_code.py")
        shutil.copyfile(assets.head(), root / "reader.npy")
        shutil.copyfile(assets.word_head(), root / "words.npz")
        if prior:
            shutil.copyfile(prior, root / "prior.npz")
        code = f"""import sys,resource
sys.path.insert(0,'.')
import phase_read,{module}
def restore(w,p):
    z={module}.solve(w,p)
    return z[0] if z.ndim==3 else z
phase_read.recover=restore
phase_read.main()
"""
        env = {
            k: "1"
            for k in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        }
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", code],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as p:
            try:
                yield Client(p, module)
            finally:
                p.stdin.close()
                if p.wait(timeout=30):
                    err = p.stderr.read().decode()
                    if err:
                        raise RuntimeError(err)


def write_factor(y, head, word, family, cap=CAP, purpose="meaning", bits_list=(3, 4, 5, 6, 8)):
    fields, tokens, planes = ff.diagnostics(y, head, word)
    policies = [dict(states=1), dict(states=0.35, facts=0.35, words=0.2, polarity=0.1)]
    trials = []
    for name, g in ff.layouts(fields, tokens):
        scores = ff.spectrum(g, planes)
        seen = set()
        for bits in bits_list:
            if g.capacity(cap, bits) <= 0:
                continue
            for k, policy in enumerate(policies):
                ids = ff.rank(g, scores, cap, bits, policy)
                if (bits, tuple(ids)) in seen:
                    continue
                seen.add((bits, tuple(ids)))
                theta = g.analyze(y)[ids] / law.A
                approx = law.A * g.expand(ids, fc.quantize(theta, bits)[1])
                risk = estimate_risk(y, approx, fields, head, word, tokens, purpose)
                trials.append((risk, g, ids, name, bits, k))
    # Common prescreen, then independent endpoint selection.
    best = None
    for _, g, ids, name, bits, k in sorted(trials, key=lambda t: t[0])[:2]:
        theta = g.fit(y, ids, family)
        wire = fc.encode(
            g, ids, theta, family, bits, cap, ("meaning", "literal", "state").index(purpose)
        )
        loss = estimate_risk(y, fc.solve(wire), fields, head, word, tokens, purpose)
        if best is None or loss < best[0]:
            r = len(ids)
            meta = dict(
                layout=name,
                bits=bits,
                policy=k,
                rank=r,
                header=32,
                membership=len(g.blob),
                indices=2 * r,
                scales=2 * r,
                coefficients=3 * r * bits,
                padding=cap - 32 - len(g.blob) - (4 + 3 * bits) * r,
                loss=loss,
            )
            best = loss, wire, meta
    return best[1:]


def persist(dest, wire, meta, start):
    assert len(wire) == CAP
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(wire)
    return dict(
        **meta,
        fit_s=clock() - start,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        sha256=hashlib.sha256(wire).hexdigest(),
        bytes=len(wire),
    )
