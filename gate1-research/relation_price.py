"""Deployment assets counted once by digest. No held outcomes are needed to price the design."""

import json
import math

from relation_isolate import shared
from surface_fit import ROOT
from turn_public import PROJECTION, SPEC

from common import digest, save_json, verify


def main():
    public = list(shared(complete=True))
    writer = verify(PROJECTION, json.loads(SPEC.read_text())[PROJECTION.name]["sha256"])
    assets = []
    seen = set()
    for path in [*public, writer]:
        sha = digest(path)
        if sha in seen:
            continue
        seen.add(sha)
        is_model = path.suffix == ".safetensors" or path.name in (
            "config.json",
            "vocab.json",
            "merges.txt",
        )
        static = path.name in ("turn-static.npz", "relation-static.npz") or path.name.startswith(
            "turn-net-"
        )
        assets.append(
            dict(
                file=path.name,
                bytes=path.stat().st_size,
                sha256=sha,
                reader=path != writer,
                model=is_model,
                static=static,
            )
        )
    data = json.loads((ROOT / "relation-blocks.json").read_text())["held"]["summary"]
    n = data["passages"]
    source = data["raw_bytes"]
    total = sum(x["bytes"] for x in assets)
    model = sum(x["bytes"] for x in assets if x["model"])
    separate = sum(x["bytes"] for x in assets if x["static"])
    reader = sum(x["bytes"] for x in assets if x["reader"])
    costs = []
    for cap in (2048, 1792):
        packet = n * cap
        saving = source - packet
        costs.append(
            dict(
                bytes_per_record=cap,
                records=n,
                source=source,
                source_saving=saving,
                packet=packet,
                calibrated_total=total + packet,
                read_only_total=reader + packet,
                projected_documents=math.ceil(total * n / saving),
                projected_drop_static=math.ceil((total - separate) * n / saving),
                projected_existing_model_drop_static=math.ceil(
                    (total - separate - model) * n / saving
                ),
            )
        )
    output = dict(
        assets=assets,
        public_model=model,
        comparison_assets=total,
        reader_assets=reader,
        static_assets=separate,
        projection=writer.stat().st_size,
        panels=costs,
    )
    print(total, model, reader, separate, costs, flush=True)
    save_json(ROOT / "relation-price.json", output)


if __name__ == "__main__":
    main()
