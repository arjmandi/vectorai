"""Reproduce the finite-rate example and a spatial influence bound in THEORY.md."""

from math import ceil, exp, lgamma, log, log2

from common import OUTPUT, save_csv, save_json
from interpreter import ROOMS
from scipy.optimize import brentq


def ambiguity(n=42):
    """Balanced elementary example. n is the frequency of each of the 48 symbols."""
    alphabet = [
        f"{who} is {polarity}in the {room}.\n"
        for who in ("John", "Mary", "Daniel", "Sandra")
        for room in ROOMS
        for polarity in ("", "not ")
    ]
    k = len(alphabet)
    size = n * sum(len(line.encode("utf-8")) for line in alphabet)
    positions = n * k
    bits = 8 * ceil(2 * size / 100)
    entropy = (lgamma(positions + 1) - k * lgamma(n + 1)) / log(2)
    gap = (entropy - bits) / positions

    def h(p):
        return -p * log2(p) - (1 - p) * log2(1 - p) + p * log2(k - 1)

    assert gap > 0
    return {
        "symbols": k,
        "positions": positions,
        "text_bytes": size,
        "cap_bytes": bits // 8,
        "needed_bits": entropy,
        "gap_per_position": gap,
        "hamming_error_floor": brentq(lambda p: h(p) - gap, 1e-14, 0.5),
    }


def tail(radius, distance):
    """Upper bound for a constant force of unit norm at distance at least r."""
    alpha = radius - 0.7
    beta = 0.18 + 0.375 * radius
    term = 1.0
    for i in range(1, distance + 1):
        term *= beta / (i + 1)
    if beta >= distance + 2:
        raise ValueError("Increase distance for geometric tail")
    return exp(max(0, alpha)) * term / (1 - beta / (distance + 2))


if __name__ == "__main__":
    save_json(OUTPUT / "counting.json", ambiguity())
    save_csv(
        OUTPUT / "locality.csv",
        [
            {"spectral_bound": w, "distance": r, "influence": tail(w, r)}
            for w in (4.5, 5, 6)
            for r in (4, 8, 12, 16, 20, 32, 64)
        ],
    )
