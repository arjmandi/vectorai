"""Verify or correct a proposed leader with positive bounds and a reflection test."""

from .crown_bounds import weights


def certify(a, b, proposed, digits):
    """Integer log scores and equal nonempty forecast. Endpoints here are inclusive."""
    n = len(a)
    if n < 3 or len(b) != n or not 1 <= digits <= 256:
        raise ValueError("Check extent and precision")
    i0, j0 = proposed
    if not 0 <= i0 <= j0 < n:
        raise ValueError("Illegal proposed address")
    scale = 10**digits
    left, right, lower = weights(a, b, scale, False)
    x, y, upper = weights(a, b, scale, True)
    if min(lower) < 1:
        raise ArithmeticError("Increase precision to enclose all masses")
    symmetric = all(a[i] - b[n - 1 - i] == a[0] - b[n - 1] for i in range(n))

    def lo(i, j):
        return sum(
            left[i][u] * right[j][v] // (3 * upper[min(3, u + 1 + v)])
            for u in range(4)
            for v in range(4)
        )

    def hi(i, z):
        return sum(
            -((-x[i][u] * z[v]) // (3 * lower[min(3, u + 1 + v)]))
            for u in range(4)
            for v in range(4)
        )

    cut = lo(i0, j0)
    # A range over end positions. Each coordinate has a separate maximum.
    size = 1 << (n - 1).bit_length()
    tree = [(0, 0, 0, 0)] * (2 * size)
    tree[size : size + n] = y
    for node in range(size - 1, 0, -1):
        tree[node] = tuple(map(max, tree[2 * node], tree[2 * node + 1]))
    probes = 0
    leaves = 0
    items = []
    for i in range(n):
        stack = [(1, 0, size)]
        while stack:
            node, start, stop = stack.pop()
            if stop <= i or start >= n:
                continue
            u = hi(i, tree[node])
            probes += 1
            if stop == start + 1:
                leaves += 1
            if u < cut:
                continue
            if stop == start + 1:
                v = lo(i, start)
                items.append((i, start, v, u))
                cut = max(cut, v)
            else:
                mid = (start + stop) // 2
                stack.extend([(node * 2 + 1, mid, stop), (node * 2, start, mid)])
    contenders = sorted([(j - i, i, j) for i, j, low, high in items if high >= cut])
    if not contenders:
        raise ArithmeticError("True best excluded")
    _, i, j = contenders[0]
    reflection = (n - 1 - j, n - 1 - i)
    tied = symmetric and len(contenders) == 2 and contenders[1][1:] == reflection
    result = (i, j) if len(contenders) == 1 or tied else None
    return dict(
        n=n,
        digits=digits,
        symmetric=int(symmetric),
        probes=probes,
        leaves=leaves,
        contenders=len(contenders),
        selected_low=cut,
        proven=int(result is not None),
        mirror_tie=int(tied),
        i=i if result is not None else -1,
        stop=j + 1 if result is not None else -1,
        corrected=int(result is not None and result != proposed),
    )
