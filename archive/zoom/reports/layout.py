"""Report geometry, deterministic typesetting, charts and visual safety checks."""

import csv
import json
import math
import unicodedata
from functools import lru_cache
from pathlib import Path

import matplotlib
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf/Vectorai-Research.pdf"
W, H = A4
L = 45
R = W - L
U = R - L
INK = "#132F34"
MID = "#41595D"
SLATE = "#55676B"
TEXT = "#1F393E"
PAPER = "#FDFCF8"
WHITE = "#FFFFFF"
TEAL = "#006B62"
SEA = "#138577"
DARK = "#063E41"
LIME = "#D9E987"
RUST = "#A94A2B"
RUSTL = "#F7E9DE"
MIST = "#E4F0EC"
LINE = "#CEDCD7"
GRAY = "#E9EBE8"
PALE = "#F1F4F0"
SKY = "#366684"
MONO = "Number"
SANS = "Book"
BOLD = "Medium"
SER = "Display"
ITAL = "Emphasis"
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
for tag, filename in [
    (SANS, "DejaVuSans"),
    (BOLD, "DejaVuSans-Bold"),
    (MONO, "DejaVuSansMono"),
    (SER, "DejaVuSerif"),
    (ITAL, "DejaVuSerif-Italic"),
]:
    pdfmetrics.registerFont(TTFont(tag, str(FONTS / (filename + ".ttf"))))


@lru_cache(maxsize=None)
def rows(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def row(table_name, **keys):
    a = [t for t in rows(table_name) if all(t[k] == str(v) for k, v in keys.items())]
    if len(a) != 1:
        raise ValueError(f"{table_name} {keys} produced {len(a)} rows")
    return a[0]


def size(s, font, pt):
    return pdfmetrics.stringWidth(s, font, pt)


def wrap(s, width, font, pt):
    out = []
    for part in s.split("\n"):
        line = ""
        for word in part.split():
            test = (line + " " + word).strip()
            if size(test, font, pt) > width + 0.001 and line:
                out.append(line)
                line = word
            else:
                line = test
        out.append(line)
    return out


class Book:
    def __init__(self, path=OUT, draft=False):
        self.path = path
        self.draft = draft
        self.error = []
        self.pages = []
        self.inks = []
        self.p = 0
        self.key = None
        self.links = []
        self.idx = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        self.c = c = Canvas(str(path), pagesize=A4, invariant=True, pageCompression=1)
        c.setTitle("Vectorai | How much of a book does an answer need?")
        c.setAuthor("Vectorai research")
        c.setSubject("Semantic zoom, repeated inference and adaptive computation")
        c.setCreator("Vectorai | Study 03")

    def box(self, x, y, w, h, fill, stroke=None, line=1, r=0):
        c = self.c
        c.setFillColor(HexColor(fill))
        if stroke:
            c.setStrokeColor(HexColor(stroke))
            c.setLineWidth(line)
        if r:
            c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=int(bool(stroke)))
        else:
            c.rect(x, H - y - h, w, h, fill=1, stroke=int(bool(stroke)))

    def dot(self, x, y, r, color=TEAL):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x, H - y, r, stroke=0, fill=1)

    def line(self, x, y, x2, y2, color=LINE, w=0.6, dash=None):
        c = self.c
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(w)
        c.setDash(dash or [])
        c.line(x, H - y, x2, H - y2)
        if dash:
            c.setDash([])

    def polyline(self, points, color=TEAL, width=1.6):
        c = self.c
        p = c.beginPath()
        p.moveTo(points[0][0], H - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, H - y)
        c.setLineJoin(1)
        c.setLineCap(1)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.drawPath(p, stroke=1, fill=0)
        c.setLineCap(0)

    def arrow(self, x, y, xx, yy, color=TEAL, w=1.15, head=3.0):
        angle = math.atan2(yy - y, xx - x)
        self.line(x, y, xx, yy, color, w)
        for t in [angle - 0.6, angle + 0.6]:
            self.line(xx, yy, xx - head * math.cos(t), yy - head * math.sin(t), color, w)

    def link(self, x, y, w, h, key):
        rect = (x, H - y - h, x + w, H - y)
        if key.startswith("https://"):
            self.c.linkURL(key, rect, relative=0, thickness=0)
        else:
            self.c.linkRect("", key, rect, relative=0, thickness=0)
        self.links.append([self.key, key])

    def label(self, x, y, s, pt=10.4, font=SANS, color=TEXT, align="left", limit=None, link=None):
        """Use a baseline measured down from the top of the sheet."""
        c = self.c
        s = unicodedata.normalize("NFC", str(s))
        width = size(s, font, pt)
        start = x - (width if align == "right" else width / 2 if align == "center" else 0)
        bad = [
            ch
            for ch in s
            if (
                ord(ch) not in pdfmetrics.getFont(font).face.charWidths
                or ch in "\u2011\u2012\u2013\u2014\u2212"
            )
        ]
        if bad:
            self.error.append([self.key, "unavailable glyph or dash", bad, s[:50]])
        if limit is not None and width > limit + 0.03:
            self.error.append([self.key, "width", round(width - limit, 1), s[:95]])
        if start < 5 or start + width > W - 5 or y < pt - 1 or y > H - 4:
            self.error.append([self.key, "outside", round(start, 1), round(y, 1), s[:60]])
        if s.strip():
            box = (start, y - pt * 0.755, start + width, y + pt * 0.17, s)
            for a, b, d, e, text in self.inks:
                if min(box[2], d) - max(box[0], a) > 0.9 and min(box[3], e) - max(box[1], b) > 0.8:
                    self.error.append([self.key, "overlap", round(y, 1), text[:36], s[:36]])
            self.inks.append(box)
        c.setFont(font, pt)
        c.setFillColor(HexColor(color))
        c.drawString(start, H - y, s)
        if link:
            self.link(start - 1, y - pt, width + 2, pt * 1.35, link)
        return width

    def par(self, y, s, x=L, width=U, pt=10.4, leading=15.4, font=SANS, color=TEXT, align="left"):
        for t in wrap(s, width, font, pt):
            self.label(x, y, t, pt, font, color, align, width)
            y += leading
        return y

    def heading(self, y, title, sub="", x=L, width=U):
        self.label(x, y, title, 13.2, BOLD, INK, limit=width)
        if sub:
            return self.par(y + 21, sub, x, width)
        return y + 21

    def note(self, y, s, x=L, width=U):
        return self.par(y, s, x, width, 8.6, 12.4, color=SLATE)

    def section(self, key, topic, title, lead, chapter=1):
        self.new(key, title, chapter)
        self.label(L, 76, topic.upper(), 9.1, MONO, TEAL, limit=U)
        end = self.par(112, title, pt=25.3, leading=29.2, font=SER, color=INK)
        end = self.par(end - 1, lead, pt=11.15, leading=16.5, color=MID)
        self.line(L, end + 3, R, end + 3)
        return end + 26

    def new(self, key, title, chapter=1, cover=False):
        if self.p:
            self.c.showPage()
        self.p += 1
        if key in self.idx:
            raise ValueError(key)
        self.idx[key] = self.p
        self.key = key
        self.pages.append(dict(key=key, title=title, number=self.p))
        self.inks = []
        c = self.c
        c.bookmarkPage(key)
        c.addOutlineEntry(title.replace("\n", " "), key, level=0)
        self.box(0, 0, W, H, PAPER)
        if cover:
            return
        self.label(L, 33, "VECTORAI", 9.6, BOLD, DARK, link="index")
        self.label(L + 69, 33, "/   STUDY 03", 8.7, MONO, SLATE)
        names = [
            ("Zoom", "opening"),
            ("Inference", "service"),
            ("Allocation", "allowance"),
            ("Decisions", "actions"),
        ]
        x = R
        for i in reversed(range(len(names))):
            caption, dest = names[i]
            w = self.label(
                x,
                33,
                caption,
                8.7,
                BOLD if chapter == i else SANS,
                TEAL if chapter == i else SLATE,
                "right",
                link=dest,
            )
            if chapter == i:
                self.line(x - w, 44, x, 44, TEAL, 1.8)
            x -= w + 16
        self.line(L, 45, R, 45)

    def stop(self, y):
        if y > 774:
            self.error.append([self.key, "content bottom", round(y, 1)])

    def foot(self, source, back="Contents"):
        self.line(L, 783, R, 783)
        self.label(L, 801, source, 7.85, SANS, SLATE, limit=U - 57)
        self.label(R, 802, f"{self.p:02}", 10.5, MONO, INK, "right")
        self.label(L, 819, back, 8.1, BOLD, TEAL, link="index")
        if self.p > 22:
            self.label(L + 67, 819, "/   Experiment guide", 8.1, SANS, SLATE, link="guide")
        else:
            self.label(L + 67, 819, "/   Methods and references", 8.1, SANS, SLATE, link="notes")
        self.label(R, 819, "VECTORAI   /   DECEMBER 2026", 7.5, MONO, SLATE, "right")

    def callout(self, y, top, s, w=U, x=L, warm=False):
        color = RUST if warm else TEAL
        lines = wrap(s, w - 34, SANS, 10.15)
        h = 45 + 14.7 * len(lines)
        self.box(x, y, w, h, RUSTL if warm else MIST)
        self.box(x, y, 2.4, h, color)
        self.label(x + 16, y + 19, top, 10.0, BOLD, color, limit=w - 32)
        self.par(y + 38, s, x + 16, w - 34, 10.15, 14.7)
        return y + h

    def two(self, y, a, b, gap=24, pt=10.2, leading=15):
        w = (U - gap) / 2
        ends = []
        for i, (label, text) in enumerate([a, b]):
            x = L + i * (gap + w)
            self.label(x, y, label, 11.0, BOLD, INK, limit=w)
            ends.append(self.par(y + 20, text, x, w, pt, leading))
        return max(ends)

    def stat(self, x, y, value, desc, w=150, color=TEAL):
        self.label(x, y, value, 22, SER, color, limit=w)
        return self.par(y + 17, desc, x, w, 8.9, 12.6, SANS, MID)

    def table(self, y, widths, items, emph=(), height=26, pt=9.6, accent=TEAL, left=(0,)):
        assert abs(sum(widths) - U) < 0.2 and all(len(r) == len(widths) for r in items)
        for i, rec in enumerate(items):
            h = height if i else 24
            if i == 0:
                self.box(L, y, U, h, DARK)
            elif i in emph:
                self.box(L, y, U, h, MIST)
            x = L
            for j, (s, w) in enumerate(zip(rec, widths, strict=True)):
                f = BOLD if i == 0 or i in emph else SANS
                font = 8.55 if i == 0 else pt
                color = WHITE if i == 0 else accent if i in emph else TEXT
                self.label(
                    x + 8 if j in left else x + w - 8,
                    y + h / 2 + font * 0.33,
                    s,
                    font,
                    f,
                    color,
                    "left" if j in left else "right",
                    w - 14,
                )
                x += w
            y += h
            if i:
                self.line(L, y, R, y, LINE, 0.45)
        return y

    def finish(self):
        for page, dest in self.links:
            if not dest.startswith("https://") and dest not in self.idx:
                raise ValueError((page, dest))
        self.c.save()
        audit = dict(output=self.path.name, pages=self.pages, links=self.links, errors=self.error)
        tmp = ROOT / "tmp/pdfs"
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / "layout.json").write_text(json.dumps(audit, indent=2))
        if self.error:
            print("Layout issues", len(self.error))
            for line in self.error[:60]:
                print(*line)
            if not self.draft:
                raise ValueError("Check layout")
        print(self.path, len(self.pages), "pages", len(self.links), "links")
