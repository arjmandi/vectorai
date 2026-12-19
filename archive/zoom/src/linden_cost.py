"""Independent traversal of the visible sets and arithmetic for the five context choices."""

import numpy as np

from .guten import check
from .linden import CHANNELS, recipients
from .linden_bill import AUX, READERS


def transfers(pack, path):
    own = 0
    interior = 0
    omitted = 0
    both = 0
    singles = 0
    for idx in recipients(pack, path):
        n = (idx >= 0).sum(1)
        last = idx.max(1)
        first = np.where(idx >= 0, idx, pack.length[:, None]).min(1)
        inner = last - first + 1 - n
        check((n > 0).all() and (inner >= 0).all() and (inner <= pack.length - n).all())
        interior += int(inner.sum())
        own += int(n.sum())
        omitted += int((pack.length - n).sum())
        # Each survivor can have one nonzero mean on each side.
        gaps = np.diff(idx, axis=1)
        both += int((first > 0).sum() + (last + 1 < pack.length).sum())
        # Question and special positions are negative sentinels.
        singles += int(((idx[:, :-1] >= 0) & (idx[:, 1:] >= 0) & (gaps == 2)).sum())
        both += 2 * int(((idx[:, :-1] >= 0) & (idx[:, 1:] >= 0) & (gaps > 1)).sum())
    return np.array([own, omitted, interior, both, singles], np.int64)


def debit(reader, base, extra, flow):
    """Count active and padded products. Keep native aggregation costs separate."""
    check(reader in READERS)
    own, omitted, interior, fields, singles = map(int, flow)
    check(
        int(extra["inactive"]) == omitted
        and int(extra["source_visits"]) == own + omitted
        and int(extra["stored"]) == own * CHANNELS
    )
    adapter = reader not in ("previous", "none")
    share = adapter and reader != "self"
    weighted = reader in ("average", "flux")
    code_adds = omitted * int(share) + interior * int(weighted)
    used = own * int(adapter) + code_adds
    raw = int(extra["msg"]) * int(adapter)
    padded = int(extra["padded_msg"]) * int(adapter)
    mac = int(base["mac"]) + raw
    padded_mac = int(base["padded_mac"]) + padded
    check(padded >= raw and padded_mac >= mac)
    return dict(
        adapter_mac=raw,
        padded_adapter_mac=padded,
        charged_mac=mac,
        padded_charged_mac=padded_mac,
        charged_fraction=mac / int(base["full"]),
        padded_charged_fraction=padded_mac / int(base["padded_full"]),
        omitted=omitted,
        interior=interior,
        own=own,
        unique_values_per_cut_total=(own * int(adapter) + omitted * int(share)) * CHANNELS,
        code_values_read=used * CHANNELS,
        gap_accumulations=code_adds * CHANNELS,
        nonempty_means=fields if weighted else (fields - singles if share else 0),
        input_array_bytes=padded // AUX * (CHANNELS * 3 + 2) * 4,
    )
