"""Shared UTF-8 constraints on public byte pieces. Never consult a document."""

import numpy as np

STATES = 8


def successor(state, b):
    if not 0 <= state < STATES or not 0 <= b < 256:
        raise ValueError("Invalid byte or state")
    if state == 0:
        if b < 128:
            return 0
        if 194 <= b <= 223:
            return 1
        if b == 224:
            return 4
        if 225 <= b <= 236 or 238 <= b <= 239:
            return 2
        if b == 237:
            return 5
        if b == 240:
            return 6
        if 241 <= b <= 243:
            return 3
        if b == 244:
            return 7
    if state in (1, 2, 3) and 128 <= b <= 191:
        return state - 1
    if state == 4 and 160 <= b <= 191 or state == 5 and 128 <= b <= 159:
        return 1
    if state == 6 and 144 <= b <= 191 or state == 7 and 128 <= b <= 143:
        return 2
    return -1


def transition(piece):
    row = []
    for start in range(STATES):
        state = start
        for b in piece:
            state = successor(state, b)
            if state < 0:
                break
        row.append(state)
    return row


def byte_alphabet():
    same = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    rem = [i for i in range(256) if i not in same]
    return {**{chr(i): i for i in same}, **{chr(256 + j): i for j, i in enumerate(rem)}}


def alphabet(tok):
    """Use the tokenizer's reversible public byte alphabet, including split characters."""
    val = byte_alphabet()
    result = np.full((tok.get_vocab_size(), STATES), -1, dtype="i1")
    for j in range(4, len(result) - 1):
        piece = bytes(val[c] for c in tok.id_to_token(j))
        result[j] = transition(piece)
    return result


def accepted(path, bank, open_edges=True):
    live = np.ones(STATES, bool) if open_edges else np.arange(STATES) == 0
    for ix in path:
        nxt = bank[ix, live]
        live[:] = False
        live[nxt[nxt >= 0]] = True
    return bool(live.any() if open_edges else live[0])


def best_path(prob, groups, bank, open_edges=True):
    """Maximize sum of log scores on a valid path, or signal an empty feasible set.

    The first or last piece of an excerpt can be inside an incomplete character.
    Each live state is allowed at these edges. All interior transitions must be valid.
    """
    if (
        prob.ndim != 2
        or prob.shape != groups.shape
        or not len(prob)
        or bank.ndim != 2
        or bank.shape[1] != STATES
    ):
        raise ValueError("Invalid dimensions")
    if (
        not np.isfinite(prob).all()
        or prob.min() < -1e-6
        or (groups < 0).any()
        or (groups >= len(bank)).any()
    ):
        raise ValueError("Invalid observation")
    local = prob.argmax(1)
    peak = groups[np.arange(len(local)), local]
    if accepted(peak, bank, open_edges):
        return local, True
    # Finite floor on valid candidates, impossible transitions have no edge.
    scores = np.where(groups > 0, np.log(np.maximum(prob.astype(float), 1.0e-30)), -np.inf)
    n, k = groups.shape
    back = np.full((n, STATES), -1, dtype="i4")
    cost = np.zeros(STATES)
    if not open_edges:
        cost[1:] = -np.inf
    trans = bank[groups]
    for j in range(n):
        live = (trans[j] >= 0) & np.isfinite(cost)[None, :]
        a, s = np.nonzero(live)
        to = trans[j, a, s].astype(int)
        value = scores[j, a] + cost[s]
        next_cost = np.full(STATES, -np.inf)
        np.maximum.at(next_cost, to, value)
        if not np.isfinite(next_cost).any():
            return local, False
        # Resolve ties by the smallest packed (candidate, previous state).
        winner = value == next_cost[to]
        entries = np.full(STATES, k * STATES, dtype=int)
        np.minimum.at(entries, to[winner], a[winner] * STATES + s[winner])
        back[j] = entries
        cost = next_cost
    final = int(cost.argmax()) if open_edges else 0
    if not np.isfinite(cost[final]):
        return local, False
    path = np.empty(n, dtype=int)
    for j in range(n - 1, -1, -1):
        if not 0 <= back[j, final] < k * STATES:
            raise ValueError("Missing transition")
        path[j], final = divmod(int(back[j, final]), STATES)
    return path, True
