"""Vector figures. All measured coordinates come from the corresponding result tables."""

from math import exp, hypot, log

from .layout import (
    BOLD,
    DARK,
    INK,
    LIME,
    LINE,
    MID,
    MIST,
    MONO,
    PALE,
    RUST,
    SANS,
    SER,
    SKY,
    SLATE,
    TEAL,
    WHITE,
    L,
    R,
    U,
    rows,
)


def direction(b, top):
    h = 266
    b.box(0, top, R + L, h, DARK)
    b.label(L, top + 24, "ONE SOURCE ADDRESS", 8.7, MONO, "#B2D6CD")
    b.label(R, top + 24, "dz/dt = 1 - z", 11.4, MONO, WHITE, "right")
    a = L + 28
    right = R - 7
    span = right - a
    base = top + 222
    scale = 116

    def X(t):
        return a + span * t / 4

    def Y(z):
        return base - z * scale

    for z, label in [(0, "0"), (0.5, "0.5"), (1, "1"), (1.5, "1.5")]:
        b.label(L, Y(z) + 3, label, 8.0, MONO, "#A6C8C1")
        b.line(a, Y(z), right, Y(z), "#628D88" if z == 1 else "#346260", 0.68, [2, 3])
    for i in range(5):
        b.label(X(i), base + 17, str(i), 8.0, MONO, "#BCD8D2", "center")
        b.line(X(i), Y(1.5), X(i), base, "#356664", 0.44)
    for i in range(24):
        for j in range(11):
            z = 0.067 + j * 0.136
            cx = X((i + 0.5) / 6)
            cy = Y(z)
            slope = -(1 - z) * scale / (span / 4)
            length = 6.5 / hypot(1, slope)
            b.arrow(
                cx - length,
                cy - length * slope,
                cx + length,
                cy + length * slope,
                "#6FA49C",
                0.78,
                2.4,
            )
    for z0, color in [(0.55, "#BCDFD6"), (1.48, "#BCDFD6"), (0, LIME)]:
        pts = [(X(i / 80), Y(1 - (1 - z0) * exp(-i / 80))) for i in range(321)]
        b.polyline(pts, color, 2.65 if not z0 else 1.3)
    x = X(log(2))
    b.line(x, Y(0.5), x, base, LIME, 1.0, [3, 3])
    b.dot(x, Y(0.5), 4, LIME)
    b.dot(x, Y(0.5), 1.6, DARK)
    b.box(x + 13, Y(0.5) - 5, 125, 21, DARK)
    b.label(x + 19, Y(0.5) + 8, "Reveal at half height", 8.9, BOLD, LIME)
    b.label(R, top + 256, "Solver time", 8.1, SANS, "#C2DFD9", "right")


def field_errors(b, y):
    # Counts of incorrect decisions on the same close-to-threshold probes.
    b.label(L, y, "Incorrect decisions near a reveal boundary", 11.9, BOLD, INK)
    b.label(R, y, "58,895 SITES", 8.5, MONO, SLATE, "right")
    y += 18
    xs = [2, 5, 9, 17, 33, 65, 129]
    a = L + 44
    right = R - 15

    def Y(v):
        return y + 133 - log(max(v, 1), 10) * 28.3

    def X(j):
        return a + (right - a) * j / (len(xs) - 1)

    for v in [10, 100, 1000, 10000]:
        b.line(a, Y(v), right, Y(v))
        b.label(a - 8, Y(v) + 2, f"{v:,}", 8.3, MONO, SLATE, "right")
    for j, k in enumerate(xs):
        b.label(X(j), y + 150, str(k), 8.6, MONO, MID, "center")
    for name, color in [("permuted", RUST), ("learned", TEAL), ("formula", SKY)]:
        data = {
            int(r["nodes"]): float(r["close_errors"])
            for r in rows("field_resolution")
            if r["field"] == name
        }
        points = [(X(j), Y(data[k])) for j, k in enumerate(xs)]
        b.polyline(points, color, 1.9)
        for x, t in points:
            b.dot(x, t, 2.8, color)
    for x, label, color in [
        (L, "Wrong parameters", RUST),
        (L + 146, "Learned velocities", TEAL),
        (L + 293, "Formula", SKY),
    ]:
        b.line(x, y + 175, x + 15, y + 175, color, 2.1)
        b.label(x + 20, y + 178, label, 9, SANS, MID)
    b.label(R, y + 178, "Nodes per site", 8.5, SANS, SLATE, "right")
    return y + 189


def bookchart(b, y, data):
    b.label(L, y, "How much evidence does a larger view recover?", 11.9, BOLD, INK)
    y += 14
    a = L + 30
    w = U - 104
    H = 139

    def x(k):
        return a + w * log(k, 32)

    def pos(v):
        return y + H - H * v

    for v in [0, 0.25, 0.5, 0.75, 1]:
        b.line(a, pos(v), a + w, pos(v), LINE, 0.65)
        b.label(a - 6, pos(v) + 3, f"{100 * v:.0f}%", 8.4, MONO, SLATE, "right")
    for k in data:
        b.label(x(k), y + H + 15, str(k), 8.3, MONO, SLATE, "center")
    for key, label, color in [
        ("any", "Any", TEAL),
        ("fraction", "Fraction", SKY),
        ("complete", "All", RUST),
    ]:
        pts = [(x(k), pos(v[key])) for k, v in data.items()]
        b.polyline(pts, color, 2.1)
        for cx, cy in pts:
            b.dot(cx, cy, 3, color)
        b.label(a + w + 9, pts[-1][1] + 3, label, 9.3, BOLD, color)
        b.label(a + w + 9, pts[-1][1] + 14, f"{100 * data[32][key]:.1f}%", 8.6, MONO, MID)
    return y + H + 26


def track(b, y, items, limit, unit="s", wide=180, pt=9.6):
    x = L + wide
    width = U - wide - 74
    for label, v, color in items:
        b.label(L, y, label, pt, BOLD if color == TEAL else SANS, INK, limit=wide - 8)
        b.box(x, y - 8, width, 9, PALE)
        b.box(x, y - 8, width * v / limit, 9, color)
        b.label(
            R,
            y,
            f"{v:,.2f} {unit}".rstrip(),
            pt,
            MONO,
            color if color != SLATE else MID,
            "right",
            74,
        )
        y += 25
    return y


def quote(b, y):
    # Bound to the first four real sentence addresses in the tea example.
    from src.semantic import Memory

    from .layout import ROOT

    memory = Memory.load(ROOT / "output/tea.vzf")
    sample = sorted(memory.units[:4], key=lambda s: s.sentence)
    assert [s.words for s in sample] == [11, 14, 7, 7]
    assert sample[0].level == sample[3].level and sample[1].level == sample[2].level
    b.label(L, y, "Position", 8.8, SANS, SLATE)
    b.label(L + 60, y, "Text in source order", 8.8, SANS, SLATE)
    b.label(R, y, "Word count", 8.8, SANS, SLATE, "right")
    b.line(L, y + 9, R, y + 9)
    y += 10
    for i, rec in enumerate(sample):
        inside = i in (1, 2)
        h = 47 if i in (0, 1) else 34
        color = TEAL if inside else RUST
        b.box(L, y, U, h, MIST if inside else "#F7F1EA")
        b.box(L, y, 2.6, h, color)
        b.label(L + 13, y + 20, str(rec.sentence), 9.2, MONO, color)
        p = b.par(y + 19, rec.text, L + 60, U - 118, 10.8, 14.4, SER, INK)
        if p - y > h + 3:
            b.error.append(["quote", i, round(p - y, 1), h])
        b.label(R - 10, y + 20, str(rec.words), 9.3, MONO, color, "right")
        b.line(L, y + h, R, y + h, WHITE, 1)
        y += h
    b.dot(L + 5, y + 18, 3.8, TEAL)
    b.label(L + 15, y + 21, "Original 21 words", 9.2, SANS, TEAL)
    b.dot(L + 155, y + 18, 3.8, RUST)
    b.label(L + 165, y + 21, "18 words added at the next complete level", 9.2, SANS, RUST)
    return y + 34


def interval_plot(b, y, items, lo=-1.5, hi=3, marks=(-1, 0, 1, 2, 3)):
    start = L + 160
    end = R - 68

    def X(z):
        return start + (z - lo) / (hi - lo) * (end - start)

    h = len(items) * 28
    for mark in marks:
        b.line(
            X(mark),
            y - 13,
            X(mark),
            y + h - 14,
            SLATE if mark == 0 else LINE,
            0.95 if mark == 0 else 0.6,
        )
        b.label(X(mark), y + h + 1, f"{mark:+g}" if mark else "0", 8.5, MONO, SLATE, "center")
    for i, (tag, mean, a, c) in enumerate(items):
        assert lo <= a <= mean <= c <= hi
        cy = y + 28 * i
        color = TEAL if a > 0 else RUST if c < 0 else SKY
        b.label(L, cy + 3, tag, 9.45, SANS, TEXT_COLOR, limit=156)
        b.line(X(a), cy, X(c), cy, color, 1.9)
        b.line(X(a), cy - 4, X(a), cy + 4, color, 1)
        b.line(X(c), cy - 4, X(c), cy + 4, color, 1)
        b.dot(X(mean), cy, 4.2, color)
        b.label(R, cy + 3, f"{mean:+.2f}", 9.65, MONO, color, "right")
    return y + h + 18


TEXT_COLOR = MID
