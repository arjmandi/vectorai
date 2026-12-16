"""Eliminate small gaps in the certificates without changing a grade or budget."""

import gzip
import json

from src.channel import Entry, pack_policy, task, unpack_policy, verify_file
from src.channel_polish import optimize
from src.channel_verify import DEFAULT
from src.velocity_store import check_seals

from .channel_records import DEST
from .common import write


def main():
    check_seals("CHANNEL-PLAN", "CHANNEL-RECORDS", "CHANNEL-RECORDS-CODE", "CHANNEL-EXACT-CODE")
    data = json.loads(gzip.decompress(DEST.read_bytes()))
    _, earlier = verify_file(data)
    cases = [Entry.from_json(v) for v in data["histogram"]]
    report = []
    for record in data["tests"]:
        view, rule = record["view"], record["rule"]
        low, high = earlier[view, rule]
        steps = 0
        if low != high:
            p = task(cases, data["blocks"], data["denom"], view, rule)
            weights, _ = unpack_policy(record)
            ok, act, prices, steps = optimize(p, weights)
            if not ok.exact:
                raise ArithmeticError("Gap remains")
            record.update(pack_policy(act, prices))
        report.append(dict(view=view, rule=rule, gap_before=float(high - low), pivots=steps))
    after, bounds = verify_file(data)
    for k, (a, b) in bounds.items():
        if not earlier[k][0] <= a == b <= earlier[k][1]:
            raise ArithmeticError("Not exact or incompatible with earlier bounds")
    before = {
        k: v for k, v in json.loads(gzip.decompress(DEST.read_bytes())).items() if k != "tests"
    }
    if any(v != data[k] for k, v in before.items()):
        raise ArithmeticError("Policy polishing altered the problem")
    DEFAULT.write_bytes(
        gzip.compress(json.dumps(data, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    )
    write("channel_exact", after)
    write("channel_pivots", report)


if __name__ == "__main__":
    main()
