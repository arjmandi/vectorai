"""Build the stand-alone, bookmarked research brief from the study artifacts."""

import csv
import os
from math import atan2, cos, sin
from pathlib import Path

import matplotlib
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/Vectorai-Book-Fields.pdf"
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
c.setTitle("Vectorai | Can a book be a differential equation?")
c.setAuthor("Vectorai research pilot")
c.setSubject("Querying a book with attention, gradient fields and a token decoder")


def table(name):
    with (ROOT / f"results/{name}.csv").open() as f:
        return list(csv.DictReader(f))


page = 0
missing = set()
TOTAL = 16
DARK = "#103D3A"
GOLD = "#DDE997"
MINT = "#B6DBCA"
PEACH = "#F9EBDF"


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
        "VECTORAI    /    BOOK MEMORY                                         13 DEC 2026",
        8.2,
        "mono",
        GRAY,
    )
    string(R, 799, f"{page:02d}   /   {TOTAL:02d}", 9, "mono", TEAL, "right")
    c.showPage()


def rule():
    global y
    line(L, y, R, y)
    y += 12


def cards(items, numberw=28, gap=11):
    global y
    for i, (title, body) in enumerate(items):
        w = U - numberw
        string(L, y + 1, f"{i + 1:02d}", 10, "mono", TEAL)
        string(L + numberw, y, title, 11.3, "bold", INK)
        y = text(L + numberw, y + 18, body, width=w, lh=14.1, size=9.85, color=GRAY) + gap
        if i < len(items) - 1:
            line(L + numberw, y, R, y)
            y += gap


def mathbox(lines, sz=12, gap=14):
    global y
    rect(L, y, U, 20 * len(lines) + 17, LIGHT)
    for i, s in enumerate(lines):
        string(L + 12, y + 11 + 20 * i, s, sz, "body", DARK)
    y += 20 * len(lines) + 17 + gap


def quote(title, desc, which=TEAL):
    global y
    h = 32 + len(wrap(desc, U - 30, "serif", 11.4)) * 17
    rect(L, y, U, h, LIGHT if which == TEAL else PEACH)
    string(L + 14, y + 9, title, 8.5, "mono", which)
    text(L + 14, y + 25, desc, U - 30, 11.4, 17, "serif", INK)
    y += h + 10


def arrow(x1, a, x2, b, color=TEAL, width=1.1, tip=4):
    line(x1, a, x2, b, color, width)
    theta = atan2(b - a, x2 - x1)
    for sign in (-1, 1):
        line(
            x2,
            b,
            x2 - tip * cos(theta + sign * 0.55),
            b - tip * sin(theta + sign * 0.55),
            color,
            width,
        )


def graph(y0, duration=5):
    """The measured first Qwen control. Coordinates are plotted with their actual values."""
    h = 192
    rect(L, y0, U, h, DARK)

    def X(t):
        return L + 36 + (U - 65) * t / duration

    def Y(z):
        return y0 + 89 - z * 67

    params = np.array([-0.9637, -0.96, -0.7857, -0.9086])
    weights = np.array([0.7, 0.1, 0.1, 0.1])

    def f(z):
        return float(weights @ np.tanh(params + 0.45 * z) - z)

    for z in (-1, 0, 1):
        line(X(0), Y(z), X(duration), Y(z), "#407266")
        string(L + 10, Y(z) - 3, str(z).replace("-", "−"), 8, "mono", MINT)
    for t in np.linspace(0.125, duration - 0.125, 18):
        for val in np.linspace(-1, 1, 10):
            ang = atan2(-67 * f(val), (U - 65) / duration)
            a, b = 6.6 * cos(ang), 6.6 * sin(ang)
            arrow(X(t) - a, Y(val) - b, X(t) + a, Y(val) + b, "#7FA79D", 0.76, 3.3)
    z = 0.0
    ts = np.linspace(0, duration, 301)
    dt = ts[1] - ts[0]
    path = c.beginPath()
    path.moveTo(X(0), H - Y(z))
    for t in ts[1:]:
        new = z + dt * f(z + dt * f(z) / 2)
        path.lineTo(X(t), H - Y(new))
        z = new
    c.setStrokeColor(HexColor(GOLD))
    c.setLineWidth(2.4)
    c.drawPath(path)
    dot(X(0), Y(0), 3, GOLD)
    dot(X(duration), Y(z), 3, GOLD)
    string(L + 35, y0 + 170, "ONE EQUATION     /     STATE OVER TIME", 8.4, "mono", MINT)
    string(R - 23, y0 + 170, "F(z) = 0  AT  −0.8688", 8.4, "mono", GOLD, "right")


def titlepage():
    global y
    start("Concept brief    /    13 December 2026")
    string(L, y, "Can a book be a", 32, "serif")
    string(L, y + 37, "differential equation?", 32, "serif", TEAL)
    y += 95
    p(
        "Yes, if we first specify what a reader should be able to ask. An equation can return attention weights exactly. The words, their order and the facts that make an answer true must still enter through its coefficients or a shared memory.",
        size=11.2,
        lh=16.8,
        gap=16,
    )
    graph(y)
    y += 202
    p(
        "A real equation from the book pilot. The arrows give the rate of change. The curve shows one state evolving toward its equilibrium. Its final number helps rank a passage.",
        size=9.05,
        lh=13.2,
        color=GRAY,
        gap=15,
    )
    label("What changes the answer?")
    p(
        "Imagine two stories with the same words. In one, Noor sends Jon a key. In the other, Jon sends Noor a key. An unordered representation loses who received it. A field drawn from that representation will be identical for both stories, however fine the grid."
    )
    note(
        "The decision",
        "Keep the idea of a queryable equation. Encode roles and importance explicitly. The evidence supports compressing a particular attention response. It gives no general reason to expect a larger grid to recover a missing fact or produce a summary.",
    )
    p(
        "Pages 2–8 explain the design and proof. Pages 9–14 test it. Pages 15–16 give a decision rule and sources. The offline lab lets you change the resolution and read the actual outputs.",
        size=9.25,
        lh=13.3,
        color=GRAY,
    )
    end()


def previous():
    global y
    start(
        "01   /   What the first study did",
        "Five questions about the first PDF",
        "I chose numerical records as a first test. That choice left out the central part of your proposal, the relationships between words. Here is the boundary of the earlier evidence.",
    )
    cards(
        [
            (
                "How was information linked to an equation?",
                "A tide record was fitted to 37 oscillators. Each obeyed y″ + ω²y = 0. Initial amplitudes and extra correction layers described the measurements. A separate generic construction stored symbol differences and summed them back. Neither encoded the meaning of a sentence.",
            ),
            (
                "What roles did information, equation and field play?",
                "Readings were the information. The equation predicted values. For your drawing, the field showed allowed tangents (1, f). A point selected a solution. The candidate y′ = y − x through (1, 1) gives y = x + 1 − exp(x − 1). The drawing and the tide test were separate.",
            ),
            (
                "Did a new AI model generate the field?",
                "No. Vision helped propose candidate equations from plots. Geometry, drawing and integration used deterministic code. The earlier study did not test a second model generating fields from a book equation. That test appears on page 7.",
            ),
            (
                "Did changing resolution improve the equation?",
                "Downsampling the supplied picture tested measurement error. Drawing a finer version of the inferred formula improved visual accuracy relative to that formula. It supplied no new observations about the original law.",
            ),
            (
                "How far did the field scale?",
                "The earlier renderer reached 8,192 pixels in width, 17,328 arrows and 340 curve segments. It was a geometric test. The new pilot evaluates billions of numerical velocities and checks whether any answers change.",
            ),
        ],
        gap=8.5,
    )
    note(
        "One distinction from the original picture",
        "A direction field supplies local tangents. A gradient field comes from a scalar potential. A gradient flow follows its negative gradient. The new design deliberately constructs true gradient flows so these words have a precise meaning.",
    )
    label("Your diagram, with the missing inputs made explicit")
    y += 2
    for i, words in enumerate(
        [
            ("Write once", "Text → addresses + values", "Store finite coefficients"),
            ("Read a question", "Query → equation → field", "Solve for attention"),
            ("Return evidence", "Weights → value blocks", "Decode ordered words"),
        ]
    ):
        width = (U - 36) / 3
        x = L + i * (width + 18)
        rect(x, y, width, 58, LIGHT if i != 1 else DARK)
        for j, s in enumerate(words):
            string(
                x + width / 2,
                y + 9 + j * 15,
                s,
                9 if not j else 8.3,
                "bold" if not j else "body",
                (GOLD if not j else WHITE) if i == 1 else (TEAL if not j else INK),
                "center",
            )
        if i < 2:
            arrow(x + width + 2, y + 29, x + width + 15, y + 29)
    y += 71
    end()


def questions():
    global y
    start(
        "02   /   Problem definition",
        "What must the book remember?",
        "Define information by the distinctions a future reader must be able to recover. The same book can support several contracts, each with a different notion of error.",
    )
    grid(
        ["Reader’s request", "What counts as success"],
        [
            ["Find evidence", "A returned passage supports the answer."],
            ["Answer a question", "The requested relation and its qualifiers are correct."],
            ["Give an overview", "The synopsis preserves salient events and chronology."],
            ["Quote a line", "Every required symbol is in its original position."],
            ["Imitate a head", "The weighted value agrees with the reference vector."],
        ],
        [31, 69],
        align="ll",
        height=25,
        size=9.25,
    )
    label("An encoder, a question and a reader")
    p(
        "Write B for an ordered book and C for its finite stored description. The encoder reads B once. A later request q can use a shared model to form a new query. The reader receives C, the query and a detail setting j. It cannot consult the original book or its original activation arrays."
    )
    mathbox(
        [
            "C = W(B)       →       field F(C, q, j)       →       solution z       →       answer R(z, C)",
            "Goal     Minimize answer loss at a fixed storage and response budget.",
        ],
        sz=11.1,
    )
    p(
        "All book-specific values, positions, correction data and model updates count as part of C. A shared dictionary is a separate cost. The task determines the loss. Predicting an embedding accurately can still be useless for quotation."
    )
    label("A limit that no field generator can avoid")
    p(
        "Suppose two books produce identical C while the correct answers differ. For the same question and shared model, every downstream step has the same output distribution. If the two books are equally likely, a reader choosing between the two answers can be right at most half the time."
    )
    note(
        "Can a read give us more?",
        "Yes for deductions, translations and connections to outside knowledge. To recover a particular missing name, the reader needs evidence that distinguishes it from the alternatives. Extra pixels and random seeds supply no such evidence.",
    )
    end()


def potential_page():
    global y
    start(
        "03   /   The mathematical link",
        "Which matrix belongs in the equation?",
        "Start with a single attention head. The cleanest description is a scalar function with two probes. One recovers the attention weights, the other recovers the content they return.",
    )
    grid(
        ["Object", "Job in the reader", "Risk if used alone"],
        [
            ["Q  ·  queries", "What to look for", "No record of what is stored"],
            ["K  ·  keys", "Where a match may occur", "Values can be changed independently"],
            ["V  ·  values", "What a match returns", "Addresses and order can be lost"],
            ["A  ·  attention", "How much to mix", "Same weights can mix different content"],
            ["AV  ·  head output", "A contextual mixture", "Many inputs can yield that mixture"],
        ],
        [22, 33, 45],
        align="lll",
        height=25,
        size=8.7,
    )
    label("One scalar function")
    p(
        "Let q be a query of width d. A key kᵢ and value vᵢ belong to each allowed position. Let r be a value probe and aᵢ an optional position marker. Use unit priors for clarity."
    )
    mathbox(
        [
            "sᵢ = q · kᵢ / √d                 Φ(q, r, a) = log Σᵢ exp(sᵢ + r · vᵢ + aᵢ)",
            "At zero probes        ∂Φ / ∂aᵢ = Aᵢ              ∇ᵣ Φ = Σᵢ Aᵢ vᵢ = AV",
        ],
        sz=12.4,
    )
    p(
        "The derivative of the logarithm divides each exponential by their sum. That is exactly softmax. Differentiating with respect to r also brings down vᵢ. Differentiating with respect to q instead would return a weighted mixture of keys divided by √d."
    )
    label("Where are the words?")
    p(
        "A reader that must quote needs ordered addresses and a way to turn values into word identities. A simple construction adds a large bonus to the requested position and uses one-hot word values. A bonus greater than log(N − 1) among N otherwise equal scores makes its word carry more than half the attention."
    )
    note(
        "What this identity proves",
        "The potential is exact for a specified head. Carrying every key and value in it can cost as much as the original arrays. Compression requires another idea. The first is to group keys with nearly the same effect on a query.",
    )
    end()


def softmax_page():
    global y
    start(
        "04   /   From equation to attention",
        "A gradient flow that computes softmax",
        "Once the scores are known, the following initial value problem returns exactly the same probabilities as attention. It also tells us what a second AI would need to draw.",
    )
    p(
        "Subtract each score sᵢ from the largest score to obtain a nonnegative gap dᵢ. Write bᵢ = dᵢ / 8. Give each address one scalar state. All states start at zero."
    )
    mathbox(
        [
            "Energy           E(z) = −Σᵢ bᵢ ( zᵢ − zᵢ³ / 3 )",
            "Field               dzᵢ / dt = −∂E / ∂zᵢ = bᵢ (1 − zᵢ²)          0 ≤ t ≤ 1",
            "Solution         zᵢ(t) = tanh(bᵢ t)",
        ],
        sz=12,
    )
    p(
        "Differentiate tanh to verify the solution. At time one take the indicated ratio, raise it to the fourth power and normalize across all addresses."
    )
    mathbox(["uᵢ = [(1 − zᵢ) / (1 + zᵢ)]⁴ = exp(−dᵢ)              pᵢ = uᵢ / Σⱼ uⱼ = Aᵢ"], sz=12.4)
    p(
        "The ratio equals exp(−2bᵢ). Taking its fourth power cancels the scale of eight. Subtracting the same maximum from all scores cancels during normalization. This proves the equivalence in exact arithmetic."
    )
    label("A worked example with two possible recipients")
    grid(
        ["Value", "Score", "Gap", "State at t = 1", "Mass", "Attention"],
        [["Jon", "log 3", "0", "0", "1", "75%"], ["Noor", "0", "log 3", "0.13647", "1/3", "25%"]],
        [17, 17, 14, 22, 12, 18],
        emph=5,
        height=24,
    )
    p(
        "The field computes how strongly to prefer each address. Swap the two value labels while preserving the logits. The winning name reverses, even though the entire gradient field stays the same."
    )
    note(
        "Why two samples can fail",
        "At states −1 and +1 every velocity above is zero. A line through those samples erases the entire field. One midpoint exposes its curvature. A higher resolution can therefore recover a distinction already present in the equation.",
    )
    end()


def mechanism():
    global y
    start(
        "05   /   The reader",
        "From the whole book back to words",
        "The implementation separates two useful jobs. One imitates a specific attention head. The other finds passages and reads their words. Their outputs require different evidence.",
    )
    label("Route A   ·   Imitate a head")
    p(
        "Encode every narrative position in its passage context. Group similar keys across the whole book. For each group retain only its count, mean key and mean value. The score for a query uses the mean key and adds the logarithm of the count. The flow on page 5 produces the weights. Mixing the mean values gives a vector."
    )
    p(
        "This grouping is exact when the keys in a group coincide. Every member then has the same unnormalized weight, so its contribution is the count times the mean value. Without member addresses, the group cannot tell us the order of its words."
    )
    rule()
    label("Route B   ·   Retrieve a passage and decode it")
    p(
        "Each passage has a normalized contextual vector. Rotate and quantize it into a short address. Compare a new query with the coded addresses. The page 5 flow can turn these scores into attention. We also tested a nonlinear rule that includes the previous, next and most similar passages."
    )
    mathbox(
        [
            "Fᵢ(z) = Σⱼ wⱼ tanh(bᵢⱼ + 0.45 z) − z               z(0) = 0",
            "w = (0.7, 0.1, 0.1, 0.1)      for self, previous, next and similar",
        ],
        sz=11.4,
    )
    p(
        "The biases b are scaled query similarities. Each address follows its own curve. The other passages influence its inputs. Once the biases are set there is no exchange between evolving states. Use the highest terminal states to select the value blocks."
    )
    quote(
        "ONE READ    /    ALICE    /    QUESTION 18",
        "What remains visible after the rest of the Cheshire Cat disappears?",
    )
    p(
        "Passage 231 had a coded similarity of 0.5371. Its four biases were 2.370, 1.580, 0.829 and 1.901. The generated curve settled at 0.97494, ahead of passages 220 and 309. The decoded passage contains “grin”. A separate language reader returned the correct answer."
    )
    note(
        "Where the book lives",
        "The address coefficients carry similarity. The ordered value coefficients carry language. The two sets of state coordinates can share a single potential by adding their energies. Stating one equation does not make the coefficients free.",
    )
    end()


def generation():
    global y
    start(
        "06   /   What the AI draws",
        "How do we generate a numeric field?",
        "A picture is useful for inspection. The solver needs a direction and a magnitude at each state. We asked two kinds of model to produce those numbers.",
    )
    label("A trained diffusion model")
    p(
        "Give a small denoising network four biases and a noisy vector. It learns to emit nine coefficients describing one velocity curve. Four reverse steps clean the coefficients. Evaluating that polynomial draws as many samples as requested. The target curves came from synthetic equations, without book text."
    )
    p(
        "The quadratic attention flow uses a second network trained on score gaps. A lookup table amortizes its work. A separate conventional neural network and direct evaluation of the formula serve as controls."
    )
    label("A language model with the formula in its prompt")
    p(
        "Qwen3 4B Instruct received 24 rounded bias tuples, each on a five-point grid and a 17-point grid. Its task was to output a JSON array of velocities. It had no calculator. All 48 responses were valid arrays. Every one repeated the input coordinates or their negatives."
    )
    grid(
        ["Method on the same 24 cases", "5 samples", "17 samples"],
        [
            ["Language model, direct prompt", "0.719561", "0.719561"],
            ["Trained conditional diffusion", "0.001832", "0.000422"],
            ["Direct neural regression", "0.001920", "0.000470"],
            ["Formula at the grid nodes", "0.001675", "0.000138"],
        ],
        [56, 22, 22],
        height=23,
        emph=2,
    )
    p(
        "Mean absolute error in the terminal state relative to the direct solution of the nonlinear equation. The displayed cases include strong matches and randomly selected passages. Smaller is better.",
        size=9.15,
        lh=13.3,
        color=GRAY,
    )
    quote(
        "THE COVER CURVE    /    FIRST 17-POINT PROMPT",
        "Correct equilibrium   −0.8688      •      Diffusion   −0.8685      •      Qwen   0",
    )
    note(
        "What this tells us",
        "A specialized numeric generator can learn this family. The comparable regression result leaves the value of diffusion open. One four-bit language model and prompt cannot establish a limit for other models, tools or visual generators.",
    )
    end()


def resolution():
    global y
    start(
        "07   /   Resolution",
        "Which resolution should mean detail?",
        "A smaller output and a coarser numerical solution are different operations. We tested them independently, then built an equation in which they coincide by design.",
    )
    grid(
        ["Control", "What actually changes"],
        [
            ["More samples of F", "More accurate local velocities for the same equation"],
            ["More integration steps", "Closer approach to the same numerical target"],
            ["More book coefficients", "More distinctions between the possible books"],
            ["A larger output budget", "More passages can be returned"],
            ["A time grid tied to salience", "Previously assigned bands can become readable"],
        ],
        [36, 64],
        align="ll",
        size=9.05,
        height=23,
    )
    label("A constructive way to make the idea work")
    p(
        "During encoding, split the book into twelve regions. In each region an AI ranks four passages for their importance to the plot. Fill later ranks by spreading out through the story. Assign rank 1 to band 0, rank 2 to band 1, ranks 3–4 to band 2 and so on."
    )
    p(
        "Multiply each word coordinate’s velocity by a time envelope. The first band uses a constant. Later bands oscillate at successively doubled frequencies. At m equally spaced left endpoints, the active bands have average one and hidden bands have average zero."
    )
    mathbox(
        [
            "h₀(t) = 1          hℓ(t) = 1 − cos(2π · 2^(ℓ−1) · t)          m = 2ʲ",
            "With this grid, a passage evolves exactly when its band ℓ ≤ j.",
        ],
        sz=11.3,
    )
    p(
        "The proof is the finite sum of equally spaced cosines. When the frequency is a multiple of m, every sampled cosine equals one. Otherwise those cosines average to zero. A change of time runs the active states for their full duration and leaves others at zero."
    )
    note(
        "The crucial limitation",
        "This is deliberately designed sampling aliasing. Three left endpoints reveal all levels. A phase shift can also break the rule. The exact continuous-time integrals are all equal. A direct hierarchy produces the same result and is simpler.",
    )
    p(
        "The technical note gives the proof, the decoder’s sign test, and the difference between state-grid interpolation error and information loss.",
        size=9.1,
        lh=13.2,
        color=GRAY,
    )
    end()


def matrix_page():
    global y
    start(
        "08   /   Evidence from two novels",
        "What should we encode?",
        "The best signal depends on the question. A representation that identifies a word at a known position can be poor at finding the passage that answers a question.",
    )
    p(
        "The pilot uses all extracted narrative chapters of Alice’s Adventures in Wonderland and The Wonderful Wizard of Oz. There are 84,765 uncased WordPiece tokens in 1,063 disjoint passages. The shared encoder is MiniLM. The last layer supplies 12 attention heads."
    )
    grid(
        ["Representation", "Find evidence", "Recover word"],
        [
            ["Input word embeddings", "22 / 72", "100.0%"],
            ["Last-layer Q", "3 / 72", "91.8%"],
            ["Last-layer K", "2 / 72", "91.8%"],
            ["Last-layer V", "34 / 72", "91.7%"],
            ["Pooled attention signature", "0 / 72", "5.7%"],
            ["Head outputs AV", "38 / 72", "16.0%"],
            ["Final contextual states", "39 / 72", "87.2%"],
        ],
        [52, 24, 24],
        height=23,
        emph=1,
    )
    p(
        "Evidence scores count questions with marked support in the top three using pooled cosine similarity. Word scores use a linear probe at 4,096 sampled positions, trained on Through the Looking-Glass and The Call of the Wild. These are separate tasks. The signature averages attention across heads and pads to a common width.",
        size=9.15,
        lh=13.45,
        color=GRAY,
    )
    label("Which search found the evidence?")
    p(
        "The nonlinear learned field and the same equation solved directly each found 33 of 72. At 33 grid nodes their sets of three agreed for every question. Direct search over the compressed addresses found 39. Weighting the same four inputs without the nonlinear field found 43. BM25 lexical search found 33."
    )
    p(
        "The attention-preserving alternative rose from 2 hits with two state samples to 39 with three. It stayed at 39 through 513. With the weighted logits it matched the direct total of 43 at 33 samples. Matching a total need not mean identical rankings."
    )
    note(
        "What failed the proposed test",
        "The pilot target was at least 80% with no more than five percentage points lost against full contextual search. Even the best ranking here reached only 59.7%. The annotations can miss alternative evidence. These two books are too few for a population claim.",
    )
    end()


def headpage():
    global y
    start(
        "09   /   Compressing a response",
        "A gain for one well-defined query",
        "If the desired answer is a vector returned by one attention head, grouping similar keys gives a concrete size–accuracy tradeoff.",
    )
    label("How much of the original response survived?")
    p(
        "In each novel we combined local token projections into a virtual book-wide head. Every query could attend to every token in that book. This extension is separate from the model’s native passage windows. We evaluated 3,668,530,077 query–key pairs in tiles and compared 256 sampled queries per book with the compressed reader."
    )
    grid(
        ["Groups", "Per-book file", "Alice error", "Oz error"],
        [
            ["1", "1,010 B", "71.37%", "80.36%"],
            ["8", "2,830 B", "34.99%", "38.72%"],
            ["64", "17,390 B", "19.06%", "21.00%"],
            ["512", "133,870 B", "9.31%", "10.91%"],
            ["4,096", "1,065,710 B", "5.49%", "5.72%"],
        ],
        [19, 31, 25, 25],
        height=24,
        emph=1,
    )
    p(
        "Relative error is the norm of the vector-output error divided by the norm of the reference outputs over those queries. The field uses 33 state samples. The file contains group means and counts. Shared software, the 41,706-byte field model and query formation are separate.",
        size=9.05,
        lh=13.3,
        color=GRAY,
    )
    label("What produced the gain?")
    p(
        "At 512 groups the file was 34.6 times smaller for Alice and 46.4 times smaller for Oz than retaining float16 keys and values of that head. Direct softmax on the same groups gave almost the same errors, 9.30% and 10.89%. The learned solver added roughly 0.15–0.17% relative error against that grouped computation."
    )
    p(
        "Uniformly sampling 512 positions gave 18.75% and 25.48% mean error over ten samples. Grouping by consecutive position gave 68.43% and 77.94%. Grouping keys by their behavior under queries has a measurable advantage here."
    )
    note(
        "Scope of the result",
        "The grouped head returns one 32-dimensional vector per supplied query. It contains no inverse map to the individual members of each group. This measurement is about approximating a function. It gives no book compression ratio at equal reading quality.",
    )
    end()


def calibration_page():
    global y
    start(
        "10   /   All twelve heads",
        "Can a better equation fit in the same space?",
        "Yes for the vector response. We improved the values inside each group using examples of how a complete head behaves. The stored number of coefficients was unchanged.",
    )
    label("Write once using probes from other books")
    p(
        "For each target novel, build 512 key groups per head. Ask the original keys and values to respond to 8,192 query vectors from The Call of the Wild. Fit replacement values by least squares with a penalty for changing them. Use 2,048 queries from Through the Looking-Glass to set the penalty. The reader keeps the fitted values and discards the original arrays."
    )
    grid(
        ["All narrative positions", "Alice", "Oz"],
        [
            ["Token queries tested", "36,219", "48,546"],
            ["Float16 K and V across 12 heads", "55.63 MB", "74.57 MB"],
            ["Fitted K, V and counts", "1.60 MB", "1.60 MB"],
            ["Mean values, direct attention error", "16.79%", "15.13%"],
            ["Fitted values, direct attention error", "2.46%", "2.04%"],
            ["Fitted values, learned field error", "2.89%", "2.38%"],
        ],
        [60, 20, 20],
        height=23,
        emph=1,
    )
    p(
        "The all-head reference covers 44.02 billion logical query–key pairs. The relative norm error combines all twelve outputs. This is a virtual global memory built from local projections. It does not represent every layer of a full-book Transformer.",
        size=9.1,
        lh=13.1,
        color=GRAY,
    )
    label("What does a faster read cost?")
    p(
        "For 256 supplied query rows on the test CPU, the full calculation took 53–72 ms. The compact field with a warm lookup took 10–11 ms. Optimized direct attention on the fitted coefficients took under 1 ms. The storage and speed gains came primarily from reducing the number of keys. Fitting the memory added 3.5–4.4 seconds after feature extraction."
    )
    p(
        "On the actual question tokens, field error was 2.97% and 2.55%. Multiplying those query vectors by two sharpened attention and increased the errors to 20.41% and 17.45%. The approximation is sensitive to its calibration domain."
    )
    note(
        "The decisive comparison for a reader",
        "We averaged the virtual head responses for each passage and question, then ranked by cosine similarity. The full and fitted field versions each found just 4 of 72 marked answers in the top three. Final contextual states found 42 with the same pooling rule. This additional test omits the special tokens used on page 9.",
    )
    end()


def words_page():
    global y
    start(
        "11   /   Decoding",
        "How much meaning came back?",
        "Accurate attention can coexist with a serious error in the text. The value decoder determines what a reader is able to say.",
    )
    label("The literal Q, K, V → field → attention → words path")
    p(
        "Using the actual final layer across all passage windows, the learned softmax flow reproduced the twelve concatenated head outputs to about 0.38% relative error at 33 samples. A shared linear decoder recovered 652 of 4,096 tested WordPieces, or 15.9%. Direct attention recovered 656. Attention was reproduced much more faithfully than the words."
    )
    label("What if the equation stores more information?")
    grid(
        ["Ordered value code", "Correct positions", "Both novels"],
        [
            ["3-bit contextual states through field", "71,765 / 84,765", "12.21 MB"],
            ["Same states, direct decoder", "73,084 / 84,765", "12.21 MB"],
            ["64 lexical signs through field", "84,765 / 84,765", "683,396 B"],
            ["Compressed token IDs", "84,765 / 84,765", "98,952 B"],
        ],
        [49, 29, 22],
        height=23,
        size=9.05,
    )
    p(
        "Sizes include passage boundaries and exclude search addresses and shared models. MB uses decimal units. General-purpose compression reduces the sign archives to 153,062 bytes. They remain larger than the direct ID baseline. Only two passages were perfect with the contextual field.",
        size=9.1,
        lh=13.5,
        color=GRAY,
    )
    quote(
        "OZ    /    PASSAGE 44    /    PRESERVED TOKENS", "“ no, i cannot do that, ” she replied …"
    )
    quote("SAME POSITION    /    INFERRED TOKENS", "“,, i can do that, ” she said …", RUST)
    p(
        "The change reverses the statement. Increasing the field grid from 33 to 65,537 nodes changed none of the 4,096 sampled token decisions with this decoder."
    )
    note(
        "Why the 64 signs worked",
        "The sign pattern derived from each input embedding uniquely identifies one of 30,522 vocabulary entries in this frozen dictionary. Reading those signs is equivalent to carrying a word code. It restores tokenizer symbols. Original casing and layout were already lost.",
    )
    end()


def scale_page():
    global y
    start(
        "12   /   Reading at several scales",
        "Does a coarse grid summarize a book?",
        "Two tests give different answers. The first held the representation fixed. The second explicitly encoded a hierarchy of importance.",
    )
    label("Test 1   ·   Change only the state grid")
    p(
        "Rank passages against the book’s center and return 12 per novel. Across grids from 2 to 65,537 samples the nonlinear field covered 4 of 18 marked plot events in Alice and 0 of 18 in Oz. At the same passage count a graph-based lexical method covered 3 in each. Merely making the field coarser did not reliably produce an overview."
    )
    label("Test 2   ·   Deliberately encode a hierarchy")
    p(
        "After the first test, we had Qwen rank four passages per region at write time. The envelope on page 8 now determines which word codes can be read. Each finer setting preserves earlier selections in story order."
    )
    grid(
        ["Intervals", "Passages per novel", "Tokens total", "Alice events", "Oz events"],
        [
            ["1", "12", "1,927", "3 / 18", "3 / 18"],
            ["2", "24", "3,910", "5 / 18", "7 / 18"],
            ["4", "48", "7,880", "11 / 18", "9 / 18"],
            ["8", "96", "15,616", "16 / 18", "12 / 18"],
            ["16", "192", "31,033", "18 / 18", "18 / 18"],
            ["64", "467 and 596", "84,765", "18 / 18", "18 / 18"],
        ],
        [15, 25, 20, 20, 20],
        height=23,
        size=9.05,
    )
    p(
        "The marked windows were defined before ranking. One overlapping passage is enough to count an event. This can both miss unmarked evidence and count a passage that supplies only part of an event. Output length increases sharply.",
        size=9.1,
        lh=13.3,
        color=GRAY,
    )
    label("Where did the improvement come from?")
    p(
        "At 48 passages per book, language-based priorities covered 20 of 36 events. Ranking by centrality within the same allocation covered 16. Starting at region midpoints covered 10. A direct index using the same language-based assignments returned exactly the same passages as the field at all seven tested settings."
    )
    note(
        "What happened when the model wrote a synopsis?",
        "Qwen wrote four sentences per novel at 12, 24 and 48 passages. In my AI review, only 4 of 24 sentences were fully supported by their own citations. Sixteen added claims and four conflicted with the cited text. One called the Rabbit the first witness. Its source explicitly named the Hatter. The lab shows every sentence and its evidence.",
    )
    end()


def speed():
    global y
    start(
        "13   /   Field size and cost",
        "Where did the large grid help?",
        "The field generator can draw dense curves quickly. A reader usually needs a small number of answers, so the important comparison includes methods that never draw the entire grid.",
    )
    label("A large grid with a measured answer")
    p(
        "We evaluated 38,268 query–passage curves across 72 questions. At 65,537 state nodes per curve this gives 2,507,969,916 numerical velocities for each method. Both methods visited every sample. The largest output tile was about 16.5 MB. No dense grid over every joint book state was built."
    )
    grid(
        ["State nodes", "Formula grid error", "Learned grid error", "Learned hits"],
        [
            ["2", "0.041532", "0.041709", "33 / 72"],
            ["9", "0.000704", "0.000910", "33 / 72"],
            ["33", "0.000044", "0.000362", "33 / 72"],
            ["257", "0.00000072", "0.000341", "33 / 72"],
            ["65,537", "0.00000005", "0.000341", "33 / 72"],
        ],
        [19, 28, 30, 23],
        height=23,
        emph=3,
    )
    p(
        "Mean absolute equilibrium error for the nonlinear law across all query–passage pairs. At large grids the generator’s prediction error dominates interpolation error.",
        size=9.15,
        lh=13.3,
        color=GRAY,
    )
    label("How quickly can the reader finish?")
    grid(
        ["Oz, one question", "33 nodes", "65,537 nodes"],
        [
            ["Evaluate the formula on the grid", "0.44 ms", "240.33 ms"],
            ["Generate coefficients with diffusion", "1.79 ms", "19.09 ms"],
            ["Fit coefficients from nine true samples", "0.47 ms", "16.81 ms"],
            ["Direct equation, 16 steps without a grid", "0.23 ms", "0.23 ms"],
        ],
        [58, 19, 23],
        height=22,
        size=9.0,
    )
    p(
        "Warm CPU medians on an Apple M1 Pro. Includes field construction and solution. The grid-free reference is repeated for comparison. Query encoding alone took 5.83 ms. Timings are local and exclude training, index construction and answer generation.",
        size=9.05,
        lh=13.2,
        color=GRAY,
    )
    note(
        "Implication",
        "The large-grid speedup over evaluating every point is real in this setup. Ordinary polynomial interpolation was faster and more accurate. Direct integration reached the required answer far sooner. The extra samples gave no retrieval gain.",
    )
    end()


def decision():
    global y
    start(
        "14   /   Decision",
        "What is worth pursuing?",
        "The most promising target is a compact, queryable approximation of a specified attention response. For book reading, the hardest problem is preserving exactly the relationships a reader will ask about.",
    )
    label("Do the returned passages help a language reader?")
    grid(
        ["Evidence supplied to Qwen", "Exact match", "Accepted", "Abstained"],
        [
            ["Title and question only", "1", "6", "1"],
            ["Field ranking, inferred words", "10", "39", "19"],
            ["Field ranking, lexical identities", "11", "38", "19"],
            ["Full contextual search, lexical identities", "11", "42", "13"],
            ["Weighted search, lexical identities", "14", "48", "11"],
            ["Marked support, lexical identities", "18", "65", "3"],
        ],
        [54, 16, 15, 15],
        height=22,
        size=8.9,
        emph=2,
    )
    p(
        "Each row covers 72 questions. Exact matching ignores case, articles and punctuation. I reviewed distinct answers grouped by question using the marked reference, allowing paraphrases. This is a subjective AI review, without independent human validation. Some genuine support may lie outside the marked IDs.",
        size=9.15,
        lh=13.25,
        color=GRAY,
    )
    label("The decisive control is a change of meaning")
    p(
        "In 128 pairs of records, two people exchanged sender and recipient roles. The same words appeared in both orders. On 256 questions the unordered control scored 128. The field scored 195. Encoding the sender explicitly from the controlled grammar gave 256, as did direct lookup. This is a narrow positive example of what information the writer needs to preserve."
    )
    label("My recommendation")
    p(
        "For a new study, make claims, participants, polarity, time and evidence addresses part of the representation. Encode levels of importance before retrieval. Compare a field reader with a direct hierarchy using the identical stored information. Include unfamiliar text and edited versions that reverse just one fact."
    )
    note(
        "A decision rule for the next round",
        "Advance only if evidence recall clears 80%, summaries cover at least ten percentage points more events at a matched length on each held-out book, and a field gives a measurable cost or quality gain over its direct counterpart. These are proposed engineering targets.",
    )
    end()


def ref(title, body, url):
    global y
    string(L, y, title, 9.7, "bold", TEAL)
    c.linkURL(
        url,
        (L, H - y - 12, L + pdfmetrics.stringWidth(title, "bold", 9.7), H - y + 2),
        relative=0,
        thickness=0,
    )
    y = text(L, y + 14, body, U, 9.15, 13.2, "body", GRAY) + 10


def sources():
    global y
    start(
        "15   /   How to verify",
        "Evidence and further reading",
        "Select a title below to open its source. The accompanying project includes the detailed derivations, coefficient files, code, prompts, individual answers and evaluation tables.",
    )
    label("Concepts and comparisons")
    ref(
        "Vaswani et al.   ·   Attention Is All You Need",
        "Scaled dot-product attention defines the target mixture. The scalar potential and scaled gradient construction on pages 4–5 are derived in the technical note.",
        "https://arxiv.org/abs/1706.03762",
    )
    ref(
        "Ramsauer et al.   ·   Hopfield Networks is All You Need",
        "An energy-based connection to associative retrieval. A general attention head can have different keys and values, which is why the extra probe matters.",
        "https://arxiv.org/abs/2008.02217",
    )
    ref(
        "Song, Meng and Ermon   ·   Denoising Diffusion Implicit Models",
        "Background for deterministic reverse steps. The small synthetic-field networks here are project-specific models.",
        "https://arxiv.org/abs/2010.02502",
    )
    ref(
        "Morris et al.   ·   Text Embeddings Reveal (Almost) As Much As Text",
        "A comparison for embedding inversion. It uses different representations, training and decoding. Its results cannot be transferred directly to this pilot.",
        "https://arxiv.org/abs/2310.06816",
    )
    ref(
        "Erkan and Radev   ·   LexRank",
        "Graph-based lexical centrality for selecting text. The implementation uses a continuous cosine similarity graph with a random walk.",
        "https://arxiv.org/abs/1109.2128",
    )
    ref(
        "Sarthi et al.   ·   RAPTOR",
        "A hierarchical approach to retrieval with summaries. It offers an architectural comparison for an explicit relationship between scale and meaning.",
        "https://arxiv.org/abs/2401.18059",
    )
    label("Models and source text")
    ref(
        "Sentence Transformers   ·   all-MiniLM-L6-v2",
        "The local encoder for passages and new questions. Earlier pretraining could have included these famous novels. The probe training split cannot rule that out.",
        "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
    )
    ref(
        "Qwen3 4B Instruct 2507   ·   MLX four-bit model",
        "Local greedy decoding. Numerical prompting, salience selection and question answering are three separate uses of this model.",
        "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit",
    )
    ref(
        "Standard Ebooks   ·   Source editions",
        "Normalized narrative chapters for Carroll, Baum and London. The source manifest records the chapter repositories and digests. Heading, figure and edition layout are outside this task.",
        "https://standardebooks.org/",
    )
    note(
        "Local evidence map",
        "THEORY.md contains the proofs. PROTOCOL.md records the pilot criteria. README.md maps results to experiments. The offline lab replays computed outputs. It includes reference text for inspection. The isolated reader runs without those references.",
    )
    end()


if __name__ == "__main__":
    for section in (
        titlepage,
        previous,
        questions,
        potential_page,
        softmax_page,
        mechanism,
        generation,
        resolution,
        matrix_page,
        headpage,
        calibration_page,
        words_page,
        scale_page,
        speed,
        decision,
        sources,
    ):
        section()
    assert page == TOTAL
    print("Missing glyphs", missing)
    c.save()
