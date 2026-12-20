"""Dry transport from an empty reader, including all eight programs."""

import json

from public_worker import worker
from refresh_fit import PROGRAMS, folder, verify_row
from refresh_run import PANEL
from surface_fit import ROOT

from common import verify


def main():
    item = json.loads((ROOT / "refresh-pilot.json").read_text())
    verify_row(item)
    with worker(PANEL.modules, PANEL.entry) as c:
        for g in PROGRAMS:
            rec = item["records"][g]
            packet = verify(folder(item) / g, rec["sha256"]).read_bytes()
            ans = c.ask(packet, [])
            info = json.loads(str(ans["info"]))
            if str(ans["expanded"]) != rec["expanded"] or info["extra"] != rec["rate"]["extra"]:
                raise ValueError("Transport error")
            print(g, len(packet), ans["y"].shape, info["extra"], flush=True)


if __name__ == "__main__":
    main()
