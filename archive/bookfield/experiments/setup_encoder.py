"""Install the public shared encoder for a fresh question. Verify its frozen digests."""

import json

from .sources import DATA, model

if __name__ == "__main__":
    expected = json.loads((DATA / "sources.json").read_text())["encoder"]
    if model() != expected:
        raise RuntimeError("The downloaded encoder differs from the frozen source manifest.")
    print("Shared MiniLM files verified.")
