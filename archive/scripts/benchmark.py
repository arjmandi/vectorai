"""Run the specified paired compression study. Everything decodes from bytes."""

import csv
import hashlib
import json
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import zfpy
import zstandard as zstd

from scripts.dictionary import rotors
from vectorai import MISSING, decode, encode, field, harmonic
from vectorai.packing import decode_layer, encode_layer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/noaa"
RESULTS = ROOT / "results"
LEVELS = (10, 1, 0)
GENERIC = ("raw", "zstd", "predictive", "ar", "progressive", "zfp")


def snapshot(key, meta):
    data = (DATA / f"{key}.i16").read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError(f"changed source {key}")
    x = np.frombuffer(data, dtype="<i2")
    if len(x) != meta["hours"] or int((x != MISSING).sum()) != meta["observed"]:
        raise ValueError(f"bad catalogue {key}")
    return x


def verify(x, out, e):
    if not np.array_equal(x == MISSING, out == MISSING):
        raise AssertionError("missingness changed")
    valid = x != MISSING
    err = out[valid].astype(float) - x[valid]
    worst = int(np.max(np.abs(err), initial=0))
    if worst > e or (e == 0 and x.tobytes() != out.tobytes()):
        raise AssertionError(f"error {worst} exceeds {e}")
    return worst, float(np.sqrt((err**2).mean()))


def baseline(x, e):
    """Favour generic coders with a free codec choice and external tolerance."""
    valid = x != MISSING
    raw = x.tobytes()
    sizes = {"raw": len(raw)}
    b = zstd.ZstdCompressor(level=19).compress(raw)
    assert zstd.ZstdDecompressor().decompress(b) == raw
    sizes["zstd"] = len(b)
    mask = np.packbits(valid, bitorder="little").tobytes() if not valid.all() else b""
    step = 2 * e + 1
    v = x[valid].astype(np.int64)
    q = (v + e) // step
    for name, use_ar in [("predictive", False), ("ar", True)]:
        body = encode_layer(q, ar=use_ar)
        # One uint16 count and a mask flag. The target e is given by the request.
        packet = struct.pack("<HB", len(x), int(bool(mask))) + mask + body
        n, has_mask = struct.unpack_from("<HB", packet)
        pos = 3 + has_mask * ((n + 7) // 8)
        m = (
            np.unpackbits(np.frombuffer(packet[3:pos], "u1"), bitorder="little", count=n).astype(
                bool
            )
            if has_mask
            else np.ones(n, bool)
        )
        rec = np.full(n, MISSING, dtype="<i2")
        rec[m] = np.clip(decode_layer(packet[pos:], int(m.sum())) * step, -32767, 32767)
        verify(x, rec, e)
        sizes[name] = len(packet)
    # zfp accuracy mode operates on floats. All int16 values are exact in float32.
    # Try its reversible mode for the exact target. Round back to the source grid.
    zbuf = zfpy.compress_numpy(v.astype(np.float32), **({"tolerance": float(e)} if e else {}))
    z = np.rint(zfpy.decompress_numpy(zbuf))
    if not np.all(np.isfinite(z)) or np.max(abs(z - v)) > e:
        raise AssertionError("zfp failed error target")
    sizes["zfp"] = len(zbuf) + len(mask) + (3 if mask else 0)
    return sizes


def per_record(key, meta, x):
    year, station, product = key.split("-")
    t = time.perf_counter_ns()
    record = encode(x)
    encode_ms = (time.perf_counter_ns() - t) / 1e6
    base = decode(record, 65534)
    if base.bound != verify(x, base.samples, 65534)[0]:
        raise AssertionError("base bound")
    other = encode(x, model="zero")
    (RESULTS / "archives" / f"{key}.vai").write_bytes(record)
    valid = x != MISSING
    params = record[base.consumed - 4 - harmonic.MODEL_BYTES : base.consumed - 4]
    # A direct weighted sum on the same grid is the identical model.
    w = np.frombuffer(params[4:], "<i2").astype(np.int64)
    d = int.from_bytes(params[:4], "little", signed=True)
    direct = (
        np.sum(harmonic.basis(len(x)) * w[None, :], axis=1) + d * harmonic.Q + 4 * harmonic.Q
    ) // (8 * harmonic.Q)
    assert np.array_equal(np.clip(direct, -32767, 32767)[valid], base.samples[valid])
    for e in LEVELS:
        sizes = baseline(x, e)
        generic = decode(other, e)
        sizes["progressive"] = generic.consumed
        verify(x, generic.samples, generic.bound)
        best = min(GENERIC, key=sizes.get)
        y = decode(record, e)
        err, rmse = verify(x, y.samples, y.bound)
        assert y.bound <= e
        if e == 0:
            assert y.consumed == len(record)
        prefix = record[: y.consumed]
        assert np.array_equal(decode(prefix, e).samples, y.samples)
        times = []
        for _ in range(5):
            start = time.perf_counter_ns()
            decode(record, e)
            times.append((time.perf_counter_ns() - start) / 1e6)
        saved = sizes[best] - y.consumed
        yield dict(
            year=int(year),
            station=station,
            name=meta["station"],
            product=product,
            hours=len(x),
            observed=meta["observed"],
            tolerance=e,
            model_bytes=base.consumed,
            model_error=base.bound,
            prefix=y.consumed,
            corrections=y.consumed - base.consumed,
            archive=len(record),
            **sizes,
            best=best,
            best_bytes=sizes[best],
            saved=saved,
            saving=saved / sizes[best],
            material=int(saved >= 1024 and 4 * saved >= sizes[best]),
            close_exact=int(10 * y.consumed <= 11 * sizes[best]) if e == 0 else "",
            actual=err,
            rmse=round(rmse, 4),
            bound=y.bound,
            decode_ms=round(float(np.median(times)), 4),
            encode_ms=round(encode_ms, 4),
        )


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for period in (str(r["year"]), "both"):
            groups[f"{r['product']}/{period}/{r['tolerance']}"].append(r)
    result = {}
    for key, rs in groups.items():

        def a(k, rs=rs):
            return np.array([r[k] for r in rs])

        total = int(sum(a("best_bytes")))
        raw = int(sum(a("raw")))
        storage = int(sum(a("prefix")))
        saving = 1 - storage / total
        # Sensitivity of the total-byte estimate to resampling the station set.
        stations = sorted(set(a("station")))
        sums = np.array(
            [
                [sum(r[k] for r in rs if r["station"] == s) for k in ("prefix", "best_bytes")]
                for s in stations
            ]
        )
        sample = np.random.default_rng(907).choice(len(sums), size=(10000, len(sums)))
        bs = sums[sample].sum(axis=1)
        result[key] = dict(
            records=len(rs),
            raw=raw,
            prefix=storage,
            baseline=total,
            raw_ratio=raw / storage,
            saving=saving,
            median_saving=float(np.median(a("saving"))),
            station_resample_95=np.percentile(1 - bs[:, 0] / bs[:, 1], [2.5, 97.5]).tolist(),
            material=int(sum(a("material"))),
            exact_pass=int(sum(a("close_exact"))) if key.endswith("/0") else None,
            faster_or_equal_bytes=int(sum(a("saved") >= 0)),
            max_error=int(max(a("actual"))),
            prefix_median=float(np.median(a("prefix"))),
            best_median=float(np.median(a("best_bytes"))),
            min_saved=int(min(a("saved"))),
            max_saved=int(max(a("saved"))),
            median_saved=float(np.median(a("saved"))),
            p95_ms=float(np.percentile(a("decode_ms"), 95)),
            median_encode_ms=float(np.median(a("encode_ms"))),
        )
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    (RESULTS / "archives").mkdir(exist_ok=True, parents=True)
    assert rotors() == harmonic.ROTATIONS.tobytes()
    catalogue = json.loads((DATA / "manifest.json").read_text())
    rows, excluded = [], []
    for key, meta in sorted(catalogue.items()):
        x = snapshot(key, meta)
        if meta["observed"] < 0.9 * len(x):
            excluded.append(key)
            continue
        chunk = list(per_record(key, meta, x))
        rows += chunk
        print(key, chunk[0]["prefix"], chunk[0]["best_bytes"], chunk[0]["best"], flush=True)
    write_csv(RESULTS / "rates.csv", rows)
    summary = dict(excluded=excluded, groups=summarize(rows))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    field.save_measurement(ROOT / "data/field.png", RESULTS)


if __name__ == "__main__":
    main()
