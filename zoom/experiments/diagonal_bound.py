"""Produce a certificate for every learned convolution of the external reader."""

import torch

from src.diagonal import layers, score_bound
from src.diagonal_bound import upper

from .common import write
from .diagonal_reader import COPY, load


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model = load("paper")
    rows = []
    for stage, layer in zip(("start", "end", "span"), layers(model), strict=True):
        a, b = upper(layer)
        maximum = (a + b - 1) // b
        distance = 10000 - maximum * 2
        if not (0 <= maximum < 4800 and distance > 200):
            raise ArithmeticError("The mask may matter on this network")
        item = dict(
            layer=stage,
            numerator=a,
            denominator=b,
            ceiling=maximum,
            margin=distance,
            estimate=score_bound(*layer),
            sha256=COPY,
        )
        print(item, flush=True)
        rows.append(item)
    write("diagonal_certificate", rows)


if __name__ == "__main__":
    main()
