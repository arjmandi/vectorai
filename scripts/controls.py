"""Sensitivity checks, separate from the primary study."""

import json

import numpy as np
import zstandard as zstd

from scripts.benchmark import DATA, RESULTS, ROOT, baseline, snapshot, verify, write_csv
from vectorai import decode, encode
from vectorai.bytefield import map_bytes, unmap_bytes


def compare(x, e=10):
    x = x.astype("<i2")
    buf = encode(x)
    out = decode(buf, e)
    verify(x, out.samples, e)
    verify(x, decode(buf).samples, 0)
    sizes = baseline(x, e)
    sizes["progressive"] = decode(encode(x, model="zero"), e).consumed
    best = min(sizes.values())
    saved = best - out.consumed
    return dict(
        n=len(x),
        prefix=out.consumed,
        archive=len(buf),
        baseline=best,
        saved=saved,
        saving=saved / best,
        material=int(4 * saved >= best and saved >= 1024),
        model_error=decode(buf, 65534).bound,
    )


def main():
    catalog = json.loads((DATA / "manifest.json").read_text())
    lengths = []
    for product in ("predictions", "hourly_height"):
        for station in ("8518750", "8410140", "1612340"):
            key = f"2023-{station}-{product}"
            x = snapshot(key, catalog[key])
            for n in (
                24,
                72,
                168,
                336,
                720,
                1440,
                2160,
                2880,
                3600,
                4320,
                5040,
                5760,
                6480,
                7200,
                7920,
                8760,
            ):
                lengths.append(dict(product=product, station=station, **compare(x[:n])))
    write_csv(RESULTS / "lengths.csv", lengths)
    # A common set of perturbations isolates the effect of scaling sensor noise.
    key = "2023-8518750-predictions"
    clean = snapshot(key, catalog[key])
    noise = []
    for seed in range(10):
        z = np.random.default_rng(seed).standard_normal(len(clean))
        for sigma in (0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 100, 200):
            noise.append(dict(seed=seed, sigma=sigma, **compare(clean + np.rint(z * sigma))))
    write_csv(RESULTS / "noise.csv", noise)
    shuffled = []
    for seed in range(5):
        shuffled.append(dict(seed=seed, **compare(np.random.default_rng(seed).permutation(clean))))
    write_csv(RESULTS / "shuffled.csv", shuffled)
    controls = []
    for name, payload in [
        ("protocol", (ROOT / "PROTOCOL.md").read_bytes()),
        ("plot PNG", (ROOT / "data/field.png").read_bytes()),
        ("random", np.random.default_rng(907).bytes(65536)),
        ("counter", bytes(range(256)) * 256),
    ]:
        code = map_bytes(payload)
        assert unmap_bytes(code) == payload
        z = zstd.ZstdCompressor(level=19).compress(payload)
        controls.append(dict(source=name, raw=len(payload), zstd=len(z), integrated=len(code)))
    write_csv(RESULTS / "bytes.csv", controls)


if __name__ == "__main__":
    main()
