"""Freeze all returned source coordinates before grading. No public labels here."""

from collections import defaultdict

from src.edge_data import digest
from src.enumeration_addresses import Surface, load, save
from src.enumeration_price import Parameters
from src.tally_choice import LEVELS
from src.tally_data import HOME, STAGES
from src.tally_display import checked
from src.tally_io import identity
from src.vertex_study import verify

from .common import write
from .tally_select import checks, data_for, frozen, read, table

FILE = HOME / "display.npz"


def label(choice, level):
    return choice + "_" + level


def replies(data):
    verify("TALLY-DISPLAY.sha256")
    wanted = table("display")
    if {r["sha256"] for r in wanted} != {digest(FILE)}:
        raise ArithmeticError("Display digest changed")
    return load(FILE, identity(data), len(data))


def main():
    checks()
    verify("TALLY-OBSERVED.sha256")
    verify("TALLY-OBSERVE-CODE.sha256")
    choices = frozen()
    data = data_for("valid")
    text = [Surface.from_request(r.x) for r in data]
    output = defaultdict(list)
    audit = []
    for epoch in sorted({d.epoch for d in choices.values()}):
        observations = read(data, "valid", epoch)
        for key, d in choices.items():
            if d.epoch != epoch:
                continue
            base = cardinal = rows = 0
            for r, x, y in zip(data, text, observations, strict=True):
                result, field = checked(d, r.x, y)
                if field is not None:
                    cardinal += len(result)
                    rows += len(field[0].spans)
                    if d.trust == 0.0:
                        direct = Parameters("any", d.temperature, d.fee, d.null, d.price)
                        other = direct.decide(r.x, y[0][STAGES.index(d.depth)], LEVELS)
                        if other != result:
                            raise ArithmeticError("Removing the count changed ordinary inference")
                        base += len(result)
                for k, spans in result.items():
                    output[label(key, k)].append(x.convert(spans))
            print("display", epoch, key, len(data), rows, cardinal, base, flush=True)
            audit.append(
                dict(
                    method=key,
                    epoch=epoch,
                    depth=d.depth,
                    n=len(data),
                    rows=rows,
                    cardinality=cardinal,
                    ordinary=base,
                    addresses=sum(len(z) for z in output[label(key, "center")]),
                )
            )
    save(FILE, output, identity(data))
    if load(FILE, identity(data), len(data)) != output:
        raise ArithmeticError("Addresses did not round trip")
    checksum = digest(FILE)
    write("tally_display", [dict(**row, sha256=checksum) for row in audit])


if __name__ == "__main__":
    main()
