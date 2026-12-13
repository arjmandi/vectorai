"""Rebuild the small local CO-OPS snapshots without modifying them by default."""

import csv
import hashlib
import io
import json
import time
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

STATIONS = {
    "8410140": "Eastport",
    "8443970": "Boston",
    "8518750": "The Battery",
    "8638610": "Sewells Point",
    "8665530": "Charleston",
    "8724580": "Key West",
    "8771450": "Galveston Pier 21",
    "9410170": "San Diego",
    "9414290": "San Francisco",
    "9447130": "Seattle",
    "9451600": "Sitka",
    "1612340": "Honolulu",
}
DIR = Path(__file__).resolve().parents[1] / "data" / "noaa"
BASE = "https://api.tidesandcurrents.noaa.gov/"
SPEEDS = BASE + "mdapi/prod/webapi/stations/8518750/harcon.json?units=metric"


def get(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=50) as r:
                body = r.read()
            if b"error" in body[:300].lower():
                raise ValueError(body[:300])
            return body
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def parse(text, year):
    start = datetime(year, 1, 1)
    n = (datetime(year + 1, 1, 1) - start).days * 24
    heights = np.full(n, -32768, dtype="<i2")
    rows = csv.reader(io.StringIO(text))
    if next(rows)[0].strip() != "Date Time":
        raise ValueError(text[:200])
    seen = set()
    for row in rows:
        t = datetime.strptime(row[0], "%Y-%m-%d %H:%M")
        hour = (t - start) // timedelta(hours=1)
        if t.minute or hour in seen or not 0 <= hour < n:
            raise ValueError(t)
        seen.add(hour)
        if row[1].strip() not in ("", "-"):
            mm = Decimal(row[1].strip()) * 1000
            if int(mm) != mm or not -32768 < mm < 32768:
                raise ValueError(mm)
            heights[hour] = int(mm)
    return heights


def main():
    DIR.mkdir(exist_ok=True, parents=True)
    spec = DIR / "constituents.json"
    if not spec.exists():
        names = {r["name"]: r["speed"] for r in json.loads(get(SPEEDS))["HarmonicConstituents"]}
        spec.write_text(json.dumps(dict(url=SPEEDS, degrees_per_hour=names), indent=2) + "\n")
    manifest_path = DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for year in [2023, 2024]:
        for prod in ["hourly_height", "predictions"]:
            for station, name in STATIONS.items():
                stem = f"{year}-{station}-{prod}"
                path = DIR / f"{stem}.i16"
                if path.exists() and stem in manifest:
                    continue
                args = dict(
                    begin_date=f"{year}0101",
                    end_date=f"{year}1231",
                    station=station,
                    product=prod,
                    datum="MLLW",
                    time_zone="gmt",
                    units="metric",
                    application="Vectorai",
                    format="csv",
                )
                if prod == "predictions":
                    args["interval"] = "h"
                url = BASE + "api/prod/datagetter?" + urlencode(args)
                try:
                    body = get(url)
                    a = parse(body.decode("utf-8-sig"), year)
                except (OSError, ValueError) as e:
                    print(stem, e, flush=True)
                    continue
                a.tofile(path)
                entry = dict(
                    station=name,
                    hours=len(a),
                    observed=int(np.sum(a != -32768)),
                    url=url,
                    source_sha256=hashlib.sha256(body).hexdigest(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                manifest[stem] = entry
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
                print(stem, entry["observed"], flush=True)
                time.sleep(0.35)


if __name__ == "__main__":
    main()
