"""Generate an original scalable mathematical plot straight from VAF1."""

import math
from fractions import Fraction

from .affine import Affine

WIDTH = 1360
HEIGHT = 1110
UNIT = 150
CX = 680
CY = 578


def slope_text(m):
    items = []
    for coeff, name in [(m.a, "x"), (m.b, "y"), (m.c, "")]:
        if not coeff:
            continue
        sign = " − " if coeff < 0 else " + "
        if not items:
            sign = "−" if coeff < 0 else ""
        number = "" if abs(coeff) == 1 and name else str(abs(coeff))
        items.append(sign + number + name)
    return "y′ = " + ("".join(items) or "0")


def functions(m):
    """Floating plot values, first and second derivatives."""
    if m.b:
        u = -m.a / m.b
        v = (u - m.c) / m.b
        k = float(m.components(Fraction(m.x0))[1])

        def at(x):
            if k and m.b * (x - m.x0) > 700:
                raise ValueError("exponential outside this floating plotter’s range")
            t = k * math.exp(m.b * (x - m.x0)) if k else 0
            return u * x + v + t, u + m.b * t, m.b * m.b * t
    else:

        def at(x):
            return m.y0 + m.a * (x * x - m.x0 * m.x0) / 2 + m.c * (x - m.x0), m.a * x + m.c, m.a

    return at


def segments(m, width, error):
    """Bound each chord by (max |y''|) h² / 8 in output pixels.

    For affine differential equations the second derivative has constant sign
    and monotone magnitude. A monotone interval beyond the chart can be skipped.
    """
    if width <= 0 or not math.isfinite(error) or error <= 0:
        raise ValueError("positive width and chord tolerance required")
    sample = functions(m)
    stack = [(-4.0, 4.0)]
    out = []
    while stack:
        a, b = stack.pop()
        ya, da, dda = sample(a)
        yb, db, ddb = sample(b)
        if ((ya > 3 and yb > 3) or (ya < -3 and yb < -3)) and da * db >= 0:
            continue
        bound = (b - a) ** 2 * max(abs(dda), abs(ddb)) / 8 * UNIT * width / WIDTH
        if not math.isfinite(bound):
            raise ValueError("plot outside floating range")
        if bound > error:
            middle = (a + b) / 2
            if middle == a or middle == b or len(out) > 200000:
                raise ValueError("requested tessellation exceeds plotter resources")
            stack.extend([(middle, b), (a, middle)])
        else:
            out.append((a, ya, b, yb, bound))
    return out


def render(model: Affine, width=1360, columns=25, error=0.1):
    if columns < 2 or columns > 500:
        raise ValueError("use 2 to 500 columns in a single plot")
    chords = segments(model, width, error)
    rows = round(columns * 0.75)
    title = slope_text(model)
    anchor = f"y({model.x0}) = {model.y0}"
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{width * HEIGHT / WIDTH:.5f}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title description">',
        f'<title id="title">{title}, {anchor}</title>',
        '<desc id="description">Right-pointing slope arrows over the domain from minus four to four, with the selected solution marked in orange.</desc>',
        '<defs><clipPath id="window"><rect x="80" y="128" width="1200" height="900"/></clipPath></defs>',
        '<rect width="100%" height="100%" fill="#fcfcf8"/>',
        '<g fill="#162f32" font-family="Arial,sans-serif">',
        '<text x="80" y="53" font-size="18" fill="#086960" letter-spacing="3">VECTORAI   /   DIRECTION FIELD</text>',
        f'<text x="80" y="101" font-size="38" font-family="Georgia,serif">{title}</text>',
        f'<text x="1280" y="98" font-size="28" fill="#ae461e" text-anchor="end">{anchor}</text>',
        '<rect x="80" y="128" width="1200" height="900" fill="white"/>',
    ]
    for i in range(-4, 5):
        x = CX + UNIT * i
        color = "#738f8e" if not i else "#d3dfdc"
        elements.append(f'<path d="M{x} 128v900" stroke="{color}" stroke-width="1.25"/>')
        elements.append(f'<text x="{x}" y="1062" text-anchor="middle" font-size="21">{i}</text>')
    for i in range(-3, 4):
        y = CY - UNIT * i
        color = "#738f8e" if not i else "#d3dfdc"
        elements.append(f'<path d="M80 {y}h1200" stroke="{color}" stroke-width="1.25"/>')
        elements.append(f'<text x="59" y="{y + 7}" text-anchor="end" font-size="21">{i}</text>')
    elements.append('<text x="1310" y="585" font-style="italic" font-size="25">x</text>')
    elements.append('<text x="675" y="104" font-style="italic" font-size="25">y</text>')
    r = 0.34 * min(1200 / columns, 900 / rows)
    elements.append(
        f'<g id="arrows" fill="none" stroke="#698c8c" stroke-width="{min(2.2, r * 0.16):.5f}" stroke-linecap="round" stroke-linejoin="round">'
    )
    for j in range(rows):
        for i in range(columns):
            x = -4 + 8 * (i + 0.5) / columns
            y = 3 - 6 * (j + 0.5) / rows
            u = CX + UNIT * x
            v = CY - UNIT * y
            theta = -math.atan(model.a * x + model.b * y + model.c)
            a, b = r * math.cos(theta), r * math.sin(theta)
            points = [
                (u - a, v - b),
                (u + a, v + b),
                (u + 0.53 * a - 0.24 * b, v + 0.53 * b + 0.24 * a),
                (u + a, v + b),
                (u + 0.53 * a + 0.24 * b, v + 0.53 * b - 0.24 * a),
            ]
            elements.append(
                '<polyline points="' + " ".join(f"{dx:.7f},{dy:.7f}" for dx, dy in points) + '"/>'
            )
    elements.append("</g>")
    path = []
    last = None
    for a, ya, b, yb, _ in chords:
        if last != a:
            path.append(f"M{CX + UNIT * a:.8f} {CY - UNIT * ya:.8f}")
        path.append(f"L{CX + UNIT * b:.8f} {CY - UNIT * yb:.8f}")
        last = b
    elements.append('<g clip-path="url(#window)">')
    elements.append(
        f'<path d="{" ".join(path)}" fill="none" stroke="#b5461b" stroke-width="5.6" stroke-linejoin="round"/>'
    )
    elements.append(
        f'<circle cx="{CX + UNIT * model.x0}" cy="{CY - UNIT * model.y0}" r="8" fill="#b5461b" stroke="white" stroke-width="3"/>'
    )
    elements.append("</g>")
    elements.append(
        f'<text x="80" y="1092" font-size="16" fill="#40595b">Analytic reconstruction   /   {columns} × {rows} slope samples</text>'
    )
    elements.append("</g></svg>")
    return "\n".join(elements) + "\n"
