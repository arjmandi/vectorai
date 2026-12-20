"""One replay to check the transport of angular signs and metadata through the isolated process."""

import json

from public_worker import worker
from sign_build import folder, verify_row
from sign_run import MODULES

from common import verify


def main():
    path = folder(dict(i=0, version="original"))
    row = json.loads((path / "receipt.json").read_text())
    verify_row(row)
    with worker(MODULES, "sign_reader") as c:
        for key in ("field", "single", "prior"):
            rec = row["records"][key]
            packet = verify(path / key, rec["sha256"]).read_bytes()
            # No graded questions. Only transport and reconstruction are being checked.
            ans = c.ask(packet, [])
            info = json.loads(str(ans["info"]))
            if str(ans["expanded"]) != rec["expanded"] or info["extra"] != rec["rate"]["extra"]:
                raise ValueError("Unstable sign reconstruction")
            print(key, len(packet), ans["y"].shape, info["extra"], flush=True)


if __name__ == "__main__":
    main()
