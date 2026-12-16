"""Fit small conditional rate certificates. The verifier derives all actions again."""

import gzip
import json
from fractions import Fraction
from hashlib import sha256

from src.channel import VIEWS, Entry
from src.channel_fit import propose, sample
from src.channel_rates import CENTI, PRICE, RATES, quantize, verify
from src.channel_verify import DEFAULT
from src.velocity_store import check_seals

from .common import write


def pack(view, centi, opt):
    return dict(
        view=view,
        centi=centi,
        price=[round(float(p) * PRICE) for p in opt["prices"]],
        priors=[quantize([Fraction(float(w)) for w in p]) for p in opt["trial"]],
    )


def main():
    check_seals(
        "CHANNEL-PLAN",
        "CHANNEL-RECORDS-CODE",
        "CHANNEL-EXACT-CODE",
        "CHANNEL-EXACT",
        "CHANNEL-RATE-CODE",
    )
    source = DEFAULT.read_bytes()
    data = json.loads(gzip.decompress(source))
    cases = [Entry.from_json(v) for v in data["histogram"]]
    points = []
    work = []
    for view in VIEWS:
        panel = sample(cases, view, data["denom"])
        previous = None
        for centi in CENTI:
            opt = propose(panel, centi / 100, previous)
            previous = opt["prices"]
            points.append(pack(view, centi, opt))
            row = dict(
                view=view,
                centi=centi,
                status=opt["status"],
                runs=opt["runs"],
                steps=opt["steps"],
                calls=opt["calls"],
                approximate_nats=opt["value"],
                approximate_correction=opt["correction"],
            )
            work.append(row)
            print("proposed", view, centi, row["status"], row["steps"], flush=True)
    obj = dict(version=1, costs=sha256(source).hexdigest(), points=points)
    payload = gzip.compress(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode(), mtime=0
    )
    checked, _ = verify(source, json.loads(gzip.decompress(payload)), verbose=True)
    RATES.write_bytes(payload)
    write("channel_rates", checked)
    write("channel_fit", work)
    print("worst", max(float(row["gap"]) for row in checked))


if __name__ == "__main__":
    main()
