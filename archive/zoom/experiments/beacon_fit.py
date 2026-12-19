"""Fit and seal four forecasts on the existing training observations."""

from hashlib import sha256

from src.beacon_model import HOME, Model, fit
from src.beacon_panel import development
from src.velocity_store import check_seals

from .common import write


def main():
    check_seals("BEACON-PLAN", "BEACON-FIT-PLAN", "BEACON-CAPTURE-CODE", "BEACON-FIT-CODE")
    values = development("tune")
    if len(values[1]) != 3072:
        raise ValueError("Wrong training file")
    log = fit(*values)
    Model()(values[0])
    meta = (HOME / "models.json").read_bytes()
    write(
        "beacon_fit",
        [
            dict(item, inventory_sha=sha256(meta).hexdigest(), inventory_bytes=len(meta))
            for item in log
        ],
    )
    print("verified", len(log), "models", sum(x["bytes"] for x in log) + len(meta), "bytes")


if __name__ == "__main__":
    main()
