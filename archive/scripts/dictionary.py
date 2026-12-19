"""Generate the shared 296-byte dictionary once. The frozen decoder needs no JSON."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rotors():
    src = json.loads((ROOT / "data/noaa/constituents.json").read_text())
    angle = np.deg2rad(list(src["degrees_per_hour"].values()))
    return (
        np.rint(np.column_stack((np.cos(angle), np.sin(angle))) * (1 << 30)).astype("<i4").tobytes()
    )


if __name__ == "__main__":
    (ROOT / "vectorai/rotors.bin").write_bytes(rotors())
