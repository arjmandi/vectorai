"""Exact shared one-message costs and the fixed-decoder control."""

import gzip
import json
from hashlib import sha256

from src.channel import VIEWS, Entry, verify_file
from src.channel_rates import RATES
from src.channel_verify import DEFAULT
from src.menu_bound import encode
from src.signal_game import ERRORS, Channel, groups, pack
from src.signal_search import fit, static
from src.signal_verify import BUDGETS, TARGET, extra, verify
from src.velocity_store import check_seals

from .common import write


class Trial:
    def __init__(self, source):
        data = json.loads(gzip.decompress(source))
        verify_file(data)
        cases = [Entry.from_json(v) for v in data["histogram"]]
        self.inputs = {view: groups(cases, view) for view in VIEWS}
        self.denom = data["denom"]
        self.reports = {}
        self.work = {}
        self.values = {}

    def run(self, view, k, e):
        key = (view, k, e)
        if key in self.values:
            return self.values[key]
        ch = Channel(k, e)
        part = self.inputs[view]
        shared, info, (low, high) = fit(part, ch, self.denom)
        trial, failed = static(part, ch, self.denom, shared)
        selected = (
            dict(separator=[encode(v) for v in trial.prices])
            if failed
            else pack(view, ch, trial.laws, trial.prices)
        )
        self.reports[key] = dict(
            shared=pack(view, ch, shared.laws, shared.prices), selected=selected
        )
        self.work[key] = dict(
            view=view,
            size=k,
            errors=e,
            **shared.diagnostics(),
            **{f"fixed_{x}": n for x, n in trial.diagnostics().items()},
        )
        print(
            *key, round(float(high), 9), info["shared_mixes"], "no" if failed else "yes", flush=True
        )
        self.values[key] = high
        return high

    def complete(self):
        for v in VIEWS:
            for k in range(1, 6):
                self.run(v, k, 0)
        for k, levels in ERRORS.items():
            series = {e: self.run("span", k, e) for e in (0, *levels)}
            for target in BUDGETS:
                while (next_error := extra(series, target)) is not None:
                    series[next_error] = self.run("span", k, next_error)
        return sorted(self.values, key=lambda key: (VIEWS.index(key[0]), *key[1:]))


def main():
    check_seals(
        "CHANNEL-EXACT", "CHANNEL-RATES", "SIGNAL-PLAN", "SIGNAL-SEARCH-CODE", "SIGNAL-CODE"
    )
    source = DEFAULT.read_bytes()
    info = RATES.read_bytes()
    run = Trial(source)
    keys = run.complete()
    book = dict(
        version=1,
        table=sha256(source).hexdigest(),
        rates=sha256(info).hexdigest(),
        reports=[run.reports[k] for k in keys],
    )
    payload = gzip.compress(
        json.dumps(book, separators=(",", ":"), sort_keys=True).encode(), mtime=0
    )
    checked = verify(source, info, json.loads(gzip.decompress(payload)))
    TARGET.write_bytes(payload)
    for name, rows in checked.items():
        write(name, rows)
    write("signal_fit", [run.work[k] for k in keys])
    print("verified", len(keys), "single-symbol comparisons", len(payload), "bytes")


if __name__ == "__main__":
    main()
