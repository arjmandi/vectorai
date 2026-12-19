"""Build the stand-alone, bookmarked research brief from the study artifacts."""

import csv
import json
import os
from math import atan2, cos, exp, sin
from pathlib import Path

import matplotlib
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from vectorai import decode

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf/Vectorai.pdf"
OUT.parent.mkdir(exist_ok=True, parents=True)
W, H = A4
L = 46
R = W - L
U = R - L
INK = "#162F32"
GRAY = "#465F62"
TEAL = "#086960"
RUST = "#AE461E"
FAINT = "#D4E1DD"
LIGHT = "#EDF5F0"
PAPER = "#FCFCF8"
WHITE = "#FFFFFF"
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf"
for tag, file in [
    ("body", "DejaVuSans"),
    ("bold", "DejaVuSans-Bold"),
    ("serif", "DejaVuSerif"),
    ("italic", "DejaVuSerif-Italic"),
    ("mono", "DejaVuSansMono"),
]:
    pdfmetrics.registerFont(TTFont(tag, str(FONT / (file + ".ttf"))))
os.environ.setdefault("SOURCE_DATE_EPOCH", "1797149399")
c = Canvas(str(OUT), pagesize=A4, invariant=True, pageCompression=1)
c.setCreator("Vectorai")
c.setTitle("Vectorai | When is an equation smaller than the data?")
c.setAuthor("Vectorai research pilot")
c.setSubject("Direction fields, the limits of precision, and a working progressive codec")


def table(name):
    with (ROOT / f"results/{name}.csv").open() as f:
        return list(csv.DictReader(f))


groups = json.loads((ROOT / "results/summary.json").read_text())["groups"]
geo = json.loads((ROOT / "results/field.json").read_text())
rates = table("rates")


def rect(x, y, w, h, fill):
    c.setFillColor(HexColor(fill))
    c.rect(x, H - y - h, w, h, stroke=0, fill=1)


def line(x1, y1, x2, y2, color=FAINT, width=0.6, dash=None):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setDash(dash or [])
    c.line(x1, H - y1, x2, H - y2)


def dot(x, y, r=2, color=TEAL):
    c.setFillColor(HexColor(color))
    c.circle(x, H - y, r, stroke=0, fill=1)


def string(x, y, s, size=10, font="body", color=INK, align="left"):
    width = pdfmetrics.stringWidth(s, font, size)
    if align == "right":
        x -= width
    if align == "center":
        x -= width / 2
    if x < L - 2 or x + width > R + 2:
        print("margin", page, round(x, 2), round(x + width, 2), s)
    for ch in s:
        if ord(ch) not in pdfmetrics.getFont(font).face.charWidths:
            missing.add((font, ch))
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(x, H - y - size * 0.77, s)


def wrap(s, width, font, size):
    rows = []
    row = ""
    for word in s.split():
        trial = (row + " " + word).lstrip()
        if row and pdfmetrics.stringWidth(trial, font, size) > width:
            rows.append(row)
            row = word
        else:
            row = trial
    if row:
        rows.append(row)
    return rows


def text(x, y, s, width=U, size=10.05, lh=14.9, font="body", color=INK):
    for row in wrap(s, width, font, size):
        string(x, y, row, size, font, color)
        y += lh
    return y


def p(s, gap=11, **opts):
    global y
    y = text(L, y, s, **opts) + gap


def label(s):
    global y
    y += 2
    string(L, y, s, 12.25, "bold", TEAL)
    y += 20


def tag(x, y, s, color=TEAL):
    string(x, y, s.upper(), 8.2, "mono", color)


def formula(s, gap=12, size=13):
    global y
    rect(L, y, U, 33, LIGHT)
    string(L + 12, y + 10, s, size, "serif")
    y += 33 + gap


def note(title, body, gap=11):
    global y
    h = 32 + len(wrap(body, U - 30, "body", 9.4)) * 13.5
    rect(L, y, U, h, LIGHT)
    rect(L, y, 2, h, TEAL)
    string(L + 14, y + 9, title, 10.1, "bold", TEAL)
    text(L + 14, y + 25, body, U - 30, size=9.4, lh=13.5)
    y += h + gap


def grid(head, rows, widths, align=None, height=24, size=9.35, emph=None, gap=15):
    global y
    align = align or ("l" + "r" * (len(widths) - 1))
    widths = np.array(widths) * U / sum(widths)
    for i, rec in enumerate([head, *rows]):
        if not i:
            rect(L, y, U, height, INK)
        elif i % 2 == 1:
            rect(L, y, U, height, LIGHT)
        x = L
        for j, (cell, w, a) in enumerate(zip(rec, widths, align, strict=True)):
            cell = str(cell)
            font = "bold" if not i or j == emph else "body"
            color = WHITE if not i else TEAL if j == emph else INK
            fs = size - 0.65 if not i else size
            if pdfmetrics.stringWidth(cell, font, fs) > w - 10:
                print(
                    "wide cell",
                    page,
                    cell,
                    round(w - 10, 1),
                    round(pdfmetrics.stringWidth(cell, font, fs), 1),
                )
            string(
                x + 6 if a == "l" else x + w - 6,
                y + (height - fs * 0.78) / 2,
                cell,
                fs,
                font,
                color,
                "left" if a == "l" else "right",
            )
            x += w
        y += height
    line(L, y, R, y)
    y += gap


def start(category, title=None, lead=None):
    global page, y
    page += 1
    c.bookmarkPage("page" + str(page))
    c.addOutlineEntry(title or "Vectorai | Research decision", "page" + str(page))
    rect(0, 0, W, H, PAPER)
    for i in range(3):
        for j in range(3):
            t = (j + i - 2) * 0.48
            x0, y0 = L + 2 + 6 * i, 28 + 6 * j
            line(x0 - 2 * cos(t), y0 - 2 * sin(t), x0 + 2 * cos(t), y0 + 2 * sin(t), TEAL, 1.35)
    string(L + 24, 28, "Vectorai", 12.6, "bold")
    string(R, 30, category.upper(), 8.7, "mono", TEAL, "right")
    line(L, 54, R, 54)
    y = 77
    if title:
        fs = 26
        while pdfmetrics.stringWidth(title, "serif", fs) > U:
            fs -= 0.5
        string(L, y, title, fs, "serif")
        y += 40
    if lead:
        p(lead, size=11.2, lh=16.8, color=GRAY, gap=18)


def end():
    print("page", page, "end", round(y))
    line(L, 787, R, 787)
    string(
        L,
        800,
        "VECTORAI    /    RESEARCH PILOT                                      13 DEC 2026",
        8.2,
        "mono",
        GRAY,
    )
    string(R, 799, f"{page:02d}   /   12", 9, "mono", TEAL, "right")
    c.showPage()


def cover_plot(top):
    h = 213
    rect(L, top, U, h, INK)

    def X(x):
        return L + U * (x + 4) / 8

    def Y(v):
        return top + h * (3 - v) / 6

    c.saveState()
    clip = c.beginPath()
    clip.rect(L, H - top - h, U, h)
    c.clipPath(clip, stroke=0)
    line(L, Y(0), R, Y(0), "#527174", 0.5)
    line(X(0), top, X(0), top + h, "#527174", 0.5)
    for x in np.linspace(-3.82, 3.82, 23):
        for v in np.linspace(-2.7, 2.7, 10):
            t = atan2(-(v - x) * h / 6, U / 8)
            dx, dy = 6.9 * cos(t), 6.9 * sin(t)
            a, b = X(x), Y(v)
            line(a - dx, b - dy, a + dx, b + dy, "#90B6B1", 0.78)
            for s in (-1, 1):
                line(
                    a + dx,
                    b + dy,
                    a + dx * 0.5 + s * dy * 0.23,
                    b + dy * 0.5 - s * dx * 0.23,
                    "#90B6B1",
                    0.78,
                )

    def v(t):
        return t + 1 - exp(t - 1)

    c.setLineCap(1)
    for t in np.arange(-4, 3, 0.01):
        line(X(t), Y(v(t)), X(t + 0.01), Y(v(t + 0.01)), "#FADB89", 2.45)
    dot(X(1), Y(1), 5.2, INK)
    dot(X(1), Y(1), 3.0, "#FADB89")
    c.restoreState()


missing = set()
page = 0
start("01    /    Decision")
string(L, 78, "When is an equation", 34, "serif")
string(L, 119, "smaller than the data?", 34, "serif")
y = 171
p(
    "A field can describe a whole family of curves. We tested how many bytes it saves when reconstructing hourly tides to within 10 mm.",
    size=11.8,
    lh=17.7,
    color=GRAY,
    gap=15,
)
cover_plot(y)
y += 223
p(
    "Candidate from the supplied image     /     y′ = y − x,   y(1) = 1     /     analytic reconstruction",
    size=8.6,
    lh=12.4,
    color=GRAY,
    gap=21,
)
for dx, number, title, sub in [
    (0, "91.8%", "Predicted heights", "24 of 24 records cleared both savings targets."),
    (
        U / 2 + 12,
        "9.4%",
        "Measured heights",
        "0 of 23 usable records cleared both savings targets.",
    ),
]:
    string(L + dx, y, number, 27, "serif", TEAL if not dx else RUST)
    string(L + dx, y + 37, title, 11, "bold")
    text(L + dx, y + 55, sub, U / 2 - 18, 9.7, 14, color=GRAY)
y += 98
line(L, y, R, y)
y += 16
p(
    "Savings compare total bytes read with the shortest tested generic encoding per station-year. We required at least 25% and 1,024 bytes saved per record. Full, exact archives saved 79.3% on predictions and 0.84% on observations. A direct harmonic formula gives the same code as the oscillator model.",
    gap=14,
)
note(
    "Decision",
    "Use the method where long records follow a known rule. The observed tides failed the savings test. Keep the visual model in the equation-discovery step and verify its proposals before storing them.",
)
end()

start(
    "02    /    Problem definition",
    "What does it mean to recover information?",
    "Define the object, the questions a reader may ask, and the error allowed in each answer. A curve, a set of samples and an image of the curve are three different objects.",
)
label("The representation contract")
p(
    "Let X be a source object from a declared class. A query q selects a target value T(X, q). An encoder E writes a finite string C. A decoder D reads a prefix of k bytes using a shared specification S. For every supported tolerance ε it must return an answer with a defensible bound."
)
formula("d( D(S, C[0:k], q), T(X, q) )  ≤  ε")
p(
    "For this pilot X is an ordered integer series on a regular grid. A read returns the whole block. The error is the largest absolute difference at any observed index. Missing indices must match exactly. At ε = 0 every sample byte must match. A point query can index that result, but the file has no sub-block seek index."
)
label("What we optimize")
p(
    "Minimize the expected bytes read over the intended mix of queries and tolerances, subject to the error contract, a cap on total stored bytes and a decode-time budget. Compare methods with identical source definitions. This is a finite, worst-case error variant of a rate-distortion problem [1]."
)
formula("B(ε) = header + model + initial state + corrections + S / M", size=12.2)
p(
    "Here S / M means the byte cost of any extra dictionary or weights shared over M records. Count indexes, masks, parameter precision, checksums and record-specific prompts too. Charge common infrastructure symmetrically. Exact storage uses the entire file even when a preview reads only a few bytes."
)
label("Three distinct promises")
p(
    "A known computable rule can yield more digits on request with more computation. A finite measurement can be read down to its recorded precision. Reconstructing unmeasured reality between samples requires additional assumptions and an uncertainty estimate."
)
p(
    "For a fixed B-bit code and n integers from an alphabet of size K, each reconstruction covers at most (2ε + 1)ⁿ inputs at integer tolerance ε. Covering all Kⁿ inputs needs B ≥ n log₂[K / (2ε + 1)]. Stronger compression requires restricting the source class or accepting different errors."
)
note(
    "A hard limit",
    "There are 2ⁿ possible n-bit strings and only 2ⁿ − 1 shorter strings. A reversible method must fail to shorten some inputs. Hiding a message in the digits of a real coefficient moves the storage cost into that coefficient.",
)
end()

start(
    "03    /    Image to equation",
    "Reading the supplied direction field",
    "The arrows specify local slopes. The highlighted trace points to one member of the solution family. These are separate pieces of evidence [2].",
)
w = 258
h = w * 950 / 1322
c.drawImage(ImageReader(str(ROOT / "data/field.png")), L, H - y - h, width=w, height=h)
x = L + w + 17
tag(x, y + 3, "Candidate initial value problem")
string(x, y + 23, "y′ = y − x", 18, "serif", TEAL)
string(x, y + 51, "y(1) = 1", 15, "serif")
string(x, y + 78, "y(x) = x + 1 − exp(x − 1)", 13.25, "serif")
text(
    x,
    y + 107,
    "At x = 1 the slope is zero. Differentiating gives 1 − exp(x − 1), which equals y − x. Varying the initial value changes the constant in x + 1 + C exp(x).",
    U - w - 17,
    9.35,
    13.55,
    color=GRAY,
)
y += h + 10
p(
    "Original PNG supplied with Vectorai    /    1,322 × 950 pixels    /    229,490 bytes",
    size=8.6,
    color=GRAY,
    lh=12.3,
    gap=16,
)
label("Recover the rule and check the stroke")
p(
    "Calibrate the axes separately over x ∈ [−4, 4], y ∈ [−3, 3]. Isolate blue arrow components, find each long axis by principal components and locate its tail on the 60-pixel lattice. Fit c + ax + by by robust angular error on 235 arrows. Every fourth lattice class is reserved for checking."
)
formula("Fitted slope  ≈  −0.00019 − 1.00021 x + 0.99928 y", size=12.8)
p(
    "For the rounded candidate y − x, the median error on 76 reserved arrows was 0.109° and the 95th percentile was 0.468°. Across 1,134 unclipped columns, the vertical difference from the green stroke centre was 0.62 pixels at the median and 2.17 pixels at the 95th percentile."
)
p(
    "Rounding the fitted coefficients and the stroke peak to integers gives the initial value problem above. Its 13-byte model file stores a format tag, three coefficients, an anchor and a checksum. The file recovers the mathematical hypothesis. It cannot reproduce the original pixels."
)
p(
    "Even a perfectly known trace g cannot identify the field on its own. For any λ, adding λ[y − g(x)] to a field that generated g leaves the slopes on that trace unchanged. Off-curve arrows are valuable because they constrain these alternatives."
)
note(
    "Why the name matters",
    "This is a direction field with tangent (1, f). A gradient field is the derivative of a scalar potential. Here ∂f/∂x = −1 while ∂1/∂y = 0, so this tangent field is not a gradient field. A finite drawing still admits infinitely many rules matching its visible samples.",
)
end()

start(
    "04    /    Accuracy",
    "Three ways precision can change",
    "A denser rendering, a more accurate numerical solution and new evidence about the source have different effects. Only the last one can resolve an ambiguity in the original data.",
)
label("1   Sample the image more finely")
p(
    "Area-average the blue mask into coarser bins, retain the calibrated lattice and repeat arrow extraction. The median angular error of the simple candidate grows as the effective number of pixels falls. This tests measurement on an existing raster. Upscaling it supplies no new observations."
)
grid(
    ["Pixels per bin", "Arrows checked", "Median error", "95th percentile"],
    [
        [
            f"{r['bin']} × {r['bin']}",
            r["test"],
            f"{r['candidate_median_deg']:.3f}°",
            f"{r['candidate_p95_deg']:.3f}°",
        ]
        for r in geo["fits"]
    ],
    [1.1, 1.1, 1.1, 1.15],
    height=21.5,
    emph=2,
)
label("2   Solve the chosen equation more accurately")
p(
    "For this affine field, bilinear interpolation of exact corner slopes already recovers the field throughout each cell. Numerical integration has its own error. The table shows absolute error at x = 3, integrating from (1, 1). The last column adds 0.001 to every slope."
)
grid(
    ["Steps from 1 to 3", "Euler", "Runge-Kutta 4", "RK4 with slope bias"],
    [
        [r["steps"], f"{r['euler']:.5f}", f"{r['rk4']:.2e}", f"{r['biased']:.6f}"]
        for r in geo["solver"][::2] + geo["solver"][-1:]
    ],
    [1.2, 0.9, 1.08, 1.4],
    height=21.5,
    emph=2,
)
label("3   Reduce uncertainty about the source")
p(
    "With initial error a and a constant slope error b, the error at distance t to the right is a exp(t) + b [exp(t) − 1]. For b = 0.001 alone, the limiting error at t = 2 is 0.006389. More solver steps cannot remove it. Different fields can agree on a finite lattice and diverge elsewhere."
)
note(
    "A certified answer for a precisely specified rule",
    "For rational x between −4 and 4, the prototype encloses exp(x − 1) by summing exact rational terms. With first omitted term uₙ and ρ = |x − 1| / (n + 1) < 1, the tail is bounded by |uₙ| / (1 − ρ). It refines until the interval meets the requested width. The guarantee assumes the candidate equation is exact.",
)
end()

start(
    "05    /    Visual inference",
    "Can a vision model read the equation?",
    "In a small, deliberately constrained experiment, visual reasoning identified structure well. Pixel geometry matched or improved coefficient accuracy without a model call.",
)
w = 275
h = w * 720 / 960
c.drawImage(ImageReader(str(ROOT / "data/challenge/sparse.png")), L, H - y - h, width=w, height=h)
x = L + w + 17
tag(x, y + 3, "Second set   /   12 panels")
text(
    x,
    y + 23,
    "Each arrow shows the tangent at a known grid point. A field uses one of six pairs of terms, plus an intercept.",
    U - w - 17,
    9.45,
    13.8,
)
text(
    x,
    y + 92,
    "In panel 07 the visual estimate was −0.2x − 1.4y + 0.2. The true coefficient on y was −1.5. That small change produced a maximum directional error of 3.38° between plotted points.",
    U - w - 17,
    9.45,
    13.8,
    color=GRAY,
)
y += h + 13
grid(
    ["Input", "Vision family", "Vision exact", "Family + fit", "Geometry only"],
    [
        ["81 arrows per field", "12 / 12", "12 / 12", "12 / 12", "12 / 12"],
        ["25 shorter arrows", "12 / 12", "10 / 12", "12 / 12", "12 / 12"],
    ],
    [1.55, 1.02, 1.02, 1.05, 1.18],
    height=24,
    emph=2,
)
label("What the assistant saw")
p(
    "The assistant in this session knew the plotting code, axis scales and candidate families. It recorded one formula per panel before opening each randomized key. The first set used 648 formulas. The second allowed 181,944 combinations of family, signed weights in tenths from 0.2 to 2, and intercepts from −1 to 1."
)
p(
    "The geometric reader estimated directions from arrow pixels. It searched the small library, or fit each family by least squares and rounded the weights on the harder set. The hybrid accepted only the visually proposed family. Scoring used exact parameter matches and angles at 256 unseen points per field."
)
note(
    "Interpretation",
    "This is one unreplicated session on clean, synthetic diagrams. It tests inverse reading, with known axes and candidate terms. It does not measure free-form image generation or performance on unrelated figures. Use a separate geometry check before accepting an equation [3].",
)
p(
    "In the forward direction, the 13-byte hypothesis generated six scalable fields at widths of 512 to 8,192 pixels. Adaptive line segments kept the sampled curve within 0.05 pixels of the analytic solution before display rasterization. The original drawing still limits our confidence in the equation.",
    size=9.15,
    lh=13.1,
    color=GRAY,
)
end()

start(
    "06    /    Candidate methods",
    "Which representation should we store?",
    "Start with the least expensive representation that meets the query contract. Render the direction field from that representation whenever a person wants to inspect it.",
)
methods = [
    (
        "Direct functions",
        "Use polynomial segments, splines, Fourier coefficients or an exact formula. They make strong controls because an equation may have the same finite description as its closed-form solution.",
    ),
    (
        "Discovered ODE",
        "For related trajectories, fit a shared law and encode each initial condition. Sparse identification searches a library of candidate terms [4]. Multiple traces can distinguish laws that agree along one observed path.",
    ),
    (
        "Sampled slopes",
        "Store a calibrated adaptive mesh and a local interpolation rule. Refine near high curvature. Mesh location, orientation, slope precision and boundary data all cost bytes. A rendered raster also spends bytes on labels and styling.",
    ),
    (
        "Learned functions",
        "Neural ODEs learn dynamics [5]. Coordinate networks such as SIREN learn a direct function [6]. COIN++ shares a network and codes per-object changes [7]. Bill all weights or amortize them over a specified corpus.",
    ),
    (
        "Images and PDEs",
        "A scalar image can be recovered from consistent spatial gradients and an anchor on each connected component. For noisy gradients solve a least-squares integration problem. PDE inpainting keeps selected pixels and a reconstruction rule [8].",
    ),
    (
        "Progressive residuals",
        "A compact model predicts the signal. Refinement layers preserve what it missed [9]. This is the chosen engineering design because every advertised tolerance can be checked against the source.",
    ),
]
for name, body in methods:
    line(L, y, R, y)
    y += 9
    string(L, y, name, 9.65, "bold", TEAL)
    y = text(L + 137, y, body, U - 137, 9.45, 13.25) + 9
line(L, y, R, y)
y += 16
label("An exact map for arbitrary files")
p(
    "Let bᵢ be byte i and b₋₁ = 0. On interval [i, i + 1), prescribe y′ = (bᵢ − bᵢ₋₁) mod 256, with y(0) = 0. Integrating gives bᵢ = y(i + 1) mod 256. The derivative still needs one symbol per byte. Both streams use Zstandard level 19. All round trips were exact.",
    size=9.6,
    lh=13.7,
)
grid(
    ["Input", "Raw bytes", "Direct Zstd", "Slope stream + Zstd"],
    [
        [r["source"], f"{int(r['raw']):,}", f"{int(r['zstd']):,}", f"{int(r['integrated']):,}"]
        for r in table("bytes")
    ],
    [1.15, 0.88, 1.02, 1.42],
    height=20.5,
    emph=3,
    gap=9,
)
p(
    "Only the repeating counter clearly benefits. In the text protocol, differencing destroys useful patterns. The original PNG and seeded random bytes also show why an invertible map alone is insufficient.",
    size=9.15,
    lh=13.2,
    color=GRAY,
)
end()

start(
    "07    /    Implemented design",
    "From a water-level record to an equation",
    "Tides offer a useful test because a compact physical model exists and the departures from that model are observable. The decoder sees only the file and a fixed library of frequencies [10, 11].",
)
label("Encode the common motion")
p(
    "Use 37 independent harmonic oscillators. Convert each published speed from degrees per hour to angular frequency ω in radians per hour. For oscillator j, the initial displacement is A and the initial velocity is ωB. The observation adds their displacements and a fitted offset d."
)
formula("u″ + ω²u = 0          u(t) = A cos(ωt) + B sin(ωt)", size=13.2)
p(
    "Fit the offset and 74 sine and cosine weights to each complete source block by least squares on observed hours. Store weights in eighths of a millimetre. At decode time, fixed-point rotations generate the basis. Round once to integer millimetres. This gives a reproducible prediction P without a neural model or network connection."
)
grid(
    ["Base record component", "Contents", "Bytes"],
    [
        ["Header and checksum", "Version, length, flags, maximum error, CRC", 13],
        ["Fitted offset", "One signed 32-bit integer", 4],
        ["Initial states", "74 signed 16-bit integers", 148],
        ["Complete-grid base", "Shared frequency dictionary already installed", 165],
    ],
    [1.47, 2.52, 0.47],
    align="llr",
    height=22,
    size=9.0,
    emph=2,
)
label("Add exactly enough information for each read")
p(
    "Let r = X − P. For an integer tolerance e, set s = 2e + 1 and store q = floor((r + e) / s). Update the prediction by s q. Integer division leaves r − s q between −e and e inclusive. This proves the bound independently of how well the equation fits."
)
p(
    "Repeat for e = 10, 1 and 0 mm, skipping unnecessary levels. At zero, the step is one and recovery is exact. A 5 mm request reads the 1 mm layer if 10 mm is insufficient. Every layer carries a size, tolerance and chained checksum. A truncated file must fail if it cannot meet the requested error."
)
note(
    "Control for the equation itself",
    "A direct harmonic sum on the same integer basis reproduced every base sample in all 47 files. It can reuse every correction bit. The oscillator interpretation gives a useful physical model, with zero measured storage advantage over this equivalent formula.",
)
end()

start(
    "08    /    Test design",
    "What would count as a useful gain?",
    "The goal is to save enough bytes to justify a specialized representation while preserving later access to the original samples. The thresholds below were chosen for this pilot before the compression comparisons.",
)
label("Primary hypothesis")
p(
    "At 10 mm maximum absolute error, at least 10 of 12 measured station-years in each calendar year must save both 25% and 1,024 bytes over the best tested generic alternative. This asks for a meaningful fractional improvement and an absolute payload larger than incidental metadata."
)
formula("Field bytes ≤ min( 0.75 × baseline,  baseline − 1,024 )", size=13.2)
p(
    "Require zero error-bound violations and a 95th percentile below 100 ms for a warm 10 mm read. Separately, require complete exact archives to use at most 110% of the best generic exact size for at least 10 stations per year. The exact archive test allows a modest cost for previews."
)
label("Data and separation")
p(
    "Use NOAA CO-OPS hourly heights in 2023 for development and 2024 for replication at the same 12 stations. Use predictions at the same places and times as a model-friendly control. The model sees each record at encode time. It never forecasts unseen measurements [10, 11]."
)
p(
    "The grid is hourly UTC relative to Mean Lower Low Water. Store integer millimetres and the gap mask. Station, start time, cadence, units and datum are common external catalogue keys. CSV syntax and quality flags are excluded. Millimetres describe stored values, without a claim about instrument accuracy."
)
p(
    "Of 24 planned measured years, San Francisco in 2024 had 3,840 of 8,784 hours. It failed the 90% coverage rule and counts against the pass target. The remaining 23 measured years and all 24 prediction years were complete. This is a fixed convenience sample."
)
label("Compare with the smallest generic file")
p(
    "For every record and tolerance, take the shortest of raw int16, Zstandard level 19, fixed-step quantization with differences or seasonal lags, an extension with fitted autoregression, the same progressive format without tides, and verified ZFP on float32 [12]. Use reversible ZFP at zero error. Charge fitted predictor weights and entropy parameters."
)
p(
    "The generic coder gets the target tolerance and a free choice among these alternatives. It can optimize each request independently. Vectorai uses one archive for all requests. The best generic result in all 141 comparisons came from the autoregression-enabled family.",
    size=9.6,
    lh=13.7,
    color=GRAY,
)
end()

start(
    "09    /    Results",
    "The hypothesis fails on measurements",
    "The physical prior saved bytes in all 23 measured records at 10 mm. The median gain was only 270 bytes per year. Even the best result, 636 bytes, fell short of the 1 KiB target.",
)
tag(L, y, "10 mm request     /     aggregate bytes read")
y += 20
for prod, name in [("hourly_height", "Measured"), ("predictions", "Predicted")]:
    g = groups[f"{prod}/both/10"]
    for k, color, title in [("baseline", "#95A6A5", "Generic"), ("prefix", TEAL, "Vectorai")]:
        string(L, y + 2, name + "  /  " + title, 9.3, "body", GRAY)
        length = g[k] / 70000 * (U - 193)
        rect(L + 132, y, length, 12, color)
        string(L + 140 + length, y + 2, f"{g[k]:,}", 9.25, "bold", INK)
        y += 20
    y += 9
rows = []
for prod, name in [("hourly_height", "Measured"), ("predictions", "Predicted")]:
    for e in [10, 1, 0]:
        g = groups[f"{prod}/both/{e}"]
        rows.append(
            [
                name,
                "Exact" if not e else f"{e} mm",
                f"{g['prefix']:,}",
                f"{g['baseline']:,}",
                f"{100 * g['saving']:.2f}%",
                f"{g['raw_ratio']:.2f}×",
            ]
        )
grid(
    ["Source", "Request", "Vectorai B", "Generic B", "Saved", "Raw / read"],
    rows,
    [1.1, 0.8, 1, 1, 0.85, 0.98],
    height=22.2,
    emph=4,
)
p(
    "Savings use the ratio of summed byte counts. The raw comparison uses two bytes per sample. A station-level bootstrap, resampling both years together 10,000 times, gave a 95% sensitivity range of 6.4% to 12.7% for measured 10 mm savings. This describes this sample only.",
    size=9.6,
    lh=13.8,
)
label("Checks against the protocol")
p(
    "Measured savings were 9.65% in 2023 and 9.21% in 2024. The primary count was 0 / 12 in both years. The predicted control passed in 12 / 12 each year, reaching at most 1 mm error even on the 10 mm request. Its generative structure is especially favorable to this model."
)
p(
    "All 141 prefix decodes met their error limits. All 47 full archives were exact. The archive-size test passed for 12 / 12 and 11 / 12 measured stations respectively. Some exact encodings grew by up to 252 bytes, even though their combined size fell slightly."
)
g = groups["hourly_height/both/10"]
p(
    f"Warm measured reads took {g['p95_ms']:.1f} ms at the 95th percentile of five-run record medians on an Apple M1 Pro. Median encoding took {g['median_encode_ms']:.1f} ms per record. These timings exclude file I/O, network, startup and visual inference.",
    size=9.2,
    lh=13.2,
    color=GRAY,
)
end()


def trace(top):
    key = "2023-8518750-hourly_height"
    v = np.fromfile(ROOT / f"data/noaa/{key}.i16", dtype="<i2").astype(float)
    raw = (ROOT / f"results/archives/{key}.vai").read_bytes()
    base = decode(raw, 65534).samples
    start = int(np.argmax(abs(base - v))) - 84
    limit = start + 169
    tag(L, top, "The Battery, New York    /    14-21 December 2023 UTC")
    for off, name, color in [(0, "Observed", TEAL), (89, "Model alone", RUST)]:
        line(R - 168 + off, top + 18, R - 154 + off, top + 18, color, 1.8)
        string(R - 149 + off, top + 14, name, 8.35, "body", GRAY)

    def X(i):
        return L + 38 + (U - 49) * i / 168

    def Y(v):
        return top + 31 + (2500 - v) / 3000 * 122

    for v0 in range(-500, 2501, 500):
        line(X(0), Y(v0), X(168), Y(v0))
        string(L + 29, Y(v0) - 3.4, f"{v0:,}", 7.85, "body", GRAY, "right")
    string(L, top + 14, "Height in millimetres", 8.55, "body", GRAY)
    for i in range(8):
        string(X(i * 24), top + 161, "Day 0" if not i else str(i), 8, "mono", GRAY, "center")
    for v0, color in [(v, TEAL), (base, RUST)]:
        series = v0[start:limit]
        for j in range(len(series) - 1):
            line(X(j), Y(series[j]), X(j + 1), Y(series[j + 1]), color, 1.45)


start(
    "10    /    Worked record",
    "The price of the missing detail",
    "At The Battery, the same 165-byte equation format describes the motion in both records. For the measured series it misses a large departure from the usual pattern.",
)
trace(y)
y += 186
p(
    "The window is centred on the largest absolute model error in the measured year. Its source is not inferred. A 10 mm reconstruction would largely overlap the recorded line at this scale.",
    size=9.2,
    lh=13.1,
    color=GRAY,
    gap=15,
)
label("One year, four possible reads")
grid(
    ["2023 at The Battery", "Model only", "Through 10 mm", "Through 1 mm", "Exact file"],
    [
        ["Measured, bytes", "165", "3,423", "6,517", "8,271"],
        ["Maximum error, mm", "1,203", "10", "1", "0"],
        ["Predicted, bytes", "165", "165", "165", "1,057"],
        ["Maximum error, mm", "1", "1", "1", "0"],
    ],
    [1.47, 0.91, 1.13, 1.11, 0.8],
    height=23,
    emph=2,
    size=9.1,
)
p(
    "At 10 mm the measured read contains 165 model bytes and 3,258 correction bytes. A generic encoder needs 3,543 bytes. For predictions, the model alone is sufficient, compared with 2,047 generic bytes. Full storage costs 8,271 and 1,057 bytes respectively."
)
label("The decoder is part of the economics")
p(
    "The 37 rotation pairs occupy 296 bytes. Charging that dictionary once to the measured collection reduces 10 mm savings from 9.44% to 9.01%. Charging every file makes the measured reads 0.47% larger. Predicted reads still save 77.06% under that charge."
)
note(
    "A break-even rule for a learned model",
    "If an extra shared model needs S bytes and each eligible file saves g bytes before the model charge, at least floor(S / g) + 1 files are needed for a positive total gain when g > 0. Count training and inference time separately. No AI weights are required by this decoder.",
)
end()


def threshold_plot(top):
    data = table("lengths")

    def x(n):
        return L + 42 + (U - 58) * n / 8760

    def v(a):
        return top + 34 + (2100 - a) / 2400 * 136

    tag(L, top, "The Battery    /    nested 2023 records    /    bytes saved at 10 mm")
    for value in (0, 500, 1024, 1500, 2000):
        line(
            x(0),
            v(value),
            x(8760),
            v(value),
            RUST if value == 1024 else FAINT,
            0.8,
            [3, 3] if value == 1024 else None,
        )
        string(L + 34, v(value) - 3.3, f"{value:,}", 8.2, "body", GRAY, "right")
    for i in (0, 1440, 2880, 4320, 5760, 7200, 8760):
        string(x(i), top + 178, f"{i:,}", 8.1, "body", GRAY, "center")
    for name, color in [("hourly_height", "#5C728B"), ("predictions", TEAL)]:
        a = [
            (x(int(d["n"])), v(int(d["saved"])))
            for d in data
            if d["station"] == "8518750" and d["product"] == name
        ]
        for p1, p2 in zip(a[:-1], a[1:], strict=True):
            line(*p1, *p2, color, 1.4)
        for xx, yy in a:
            dot(xx, yy, 2.1, color)
    string(x(6070), v(1710), "Predicted", 9.0, "bold", TEAL)
    string(x(6640), v(410), "Measured", 9.0, "bold", "#506783")
    string(x(280), v(1024) - 14, "1 KiB hurdle", 8.4, "bold", RUST)
    string(L + U / 2, top + 193, "Hourly samples", 8.6, "body", GRAY, "center")


start(
    "11    /    Scale and noise",
    "How large should a message be?",
    "A useful unit is a long block that shares one compact rule. The answer depends on the size of the description, the baseline rate and how quickly unexplained details accumulate.",
)
threshold_plot(y)
y += 222
p(
    "Let the generic cost be h + gn bytes and the field cost H + rn for n samples, including all fixed charges. In the usual case H > h, meeting both pilot thresholds requires g > r and 0.75g > r. Under those assumptions the first possible integer n is the ceiling of the larger term below."
)
formula("max{ (H − h + 1,024) / (g − r),  (H − 0.75h) / (0.75g − r) }", size=12.1)
p(
    "The actual rates vary with length, so we measured 16 nested prefixes per source. For The Battery predictions, 336 hours lost 4 bytes, 720 saved 94, and 5,040 saved 1,058. That was the first tested length meeting both criteria. Eastport first passed at 2,880 hours and Honolulu at 7,200. No measured series passed in this sweep."
)
label("Noise can erase the advantage")
p(
    "Add rounded Gaussian noise to all 8,760 New York predictions. Each column gives the median over ten fixed seeds. All ten trials passed both targets at 10 mm noise. None passed at 15 mm. Randomly reordering the clean record cost 149 to 162 extra bytes in five trials."
)
grid(
    ["Noise σ, mm", "0", "5", "10", "15", "20", "50", "100"],
    [
        ["Bytes saved", "1,882", "1,802", "1,164", "946", "806", "380", "150"],
        ["Relative gain", "91.9%", "79.5%", "44.0%", "32.0%", "24.9%", "9.0%", "2.9%"],
    ],
    [1.44, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
    height=22,
    size=9.0,
    gap=10,
)
p(
    "These sensitivity tests use a 10 mm target for every read. The full exact file retains the added noise. Weather need not resemble this noise model.",
    size=9.2,
    lh=13.6,
    color=GRAY,
)
end()

start(
    "12    /    Recommendation",
    "What to build next",
    "Keep the inverse problem and the storage problem separate. A model can identify a useful law from a picture even when a conventional predictor wins the byte comparison.",
)
label("A decision rule for Vectorai")
p(
    "At encode time, compare the fitted equation, an equivalent direct function and a generic predictor on the intended mix of reads. Include a mode identifier and all refinements. Choose the shorter verified file. If no model clears the engineering threshold, retain the generic path. The current prototype exposes the choices separately so the comparison stays visible."
)
p(
    "For graphs, use a vision model to propose the axes, equation family and anchor. Fit parameters numerically and check unseen arrows and curve points. If multiple laws pass, report the ambiguity. For known equations, evaluate the field directly at requested coordinates and render as needed."
)
label("Two tests worth funding")
p(
    "1. Freeze a larger image test with unseen laws, distorted axes, clutter and an explicit “unknown” option. Compare geometry alone, vision alone and the hybrid on held-out angular error, solution error, abstention and cost. Require the hybrid to lower median solution error by 20% without increasing large errors."
)
p(
    "2. Repeat the compression test on unseen sites and a second source, such as repeated instrument decay traces. Compare oscillator or decay models with direct functions, learned predictors and a tuned scientific codec. Require the same byte, latency and fidelity gates. Release all failed cases."
)
label("Evidence and further reading")
refs = [
    (
        "Shannon · Coding Theorems for a Discrete Source With a Fidelity Criterion",
        "https://gwern.net/doc/cs/algorithm/information/1959-shannon.pdf",
    ),
    (
        "OpenStax · Direction Fields and Numerical Methods, Calculus Volume 2, §4.2",
        "https://openstax.org/books/calculus-volume-2/pages/4-2-direction-fields-and-numerical-methods",
    ),
    (
        "Rahmanzadehgervi et al. · Fine visual detail in vision-language models",
        "https://arxiv.org/abs/2407.06581",
    ),
    (
        "Brunton, Proctor & Kutz · Sparse identification of nonlinear dynamical systems",
        "https://arxiv.org/abs/1509.03580",
    ),
    ("Chen et al. · Neural Ordinary Differential Equations", "https://arxiv.org/abs/1806.07366"),
    (
        "Sitzmann et al. · Implicit Neural Representations with Periodic Activation Functions",
        "https://arxiv.org/abs/2006.09661",
    ),
    (
        "Dupont et al. · COIN++ for compression across modalities",
        "https://arxiv.org/abs/2201.12904",
    ),
    (
        "Hoeltgen et al. · Optimising Spatial and Tonal Data for PDE-based Inpainting",
        "https://arxiv.org/abs/1506.04566",
    ),
    (
        "Magri & Lindstrom · A General Framework for Progressive Data Compression and Retrieval",
        "https://arxiv.org/abs/2308.11759",
    ),
    (
        "NOAA CO-OPS · Data retrieval API for hourly heights and predictions",
        "https://api.tidesandcurrents.noaa.gov/api/prod/",
    ),
    (
        "NOAA CO-OPS · About Harmonic Constituents",
        "https://tidesandcurrents.noaa.gov/about_harmonic_constituents.html",
    ),
    (
        "LLNL · ZFP fixed-accuracy and reversible modes",
        "https://zfp.readthedocs.io/en/develop/faq.html",
    ),
]
for i, (title, url) in enumerate(refs, 1):
    string(L, y, f"[{i}]", 8.4, "mono", GRAY)
    string(L + 28, y, title, 8.7, "body", TEAL)
    c.linkURL(url, (L + 23, H - y - 10, R, H - y + 2), relative=0, thickness=0)
    y += 14.1
y += 9
p(
    "The project includes the protocol, source snapshots, station-level measurements, archives, visual guesses, tests and Python source. Open the offline demo to vary the field and the precision target. The study is for research only.",
    size=9.0,
    lh=13.1,
    color=GRAY,
)
end()
if missing:
    raise ValueError(f"Unsupported glyphs: {missing}")
c.save()
