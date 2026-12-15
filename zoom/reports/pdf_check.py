"""Inspect both published PDFs independently, including fonts, print references and link targets."""

import hashlib
from pathlib import Path
from urllib.parse import urlsplit

from pypdf import PdfReader

HOME = Path(__file__).resolve().parents[1] / "output" / "pdf"


def checked_links(doc, page, pages):
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    if abs(width - 595.28) > 0.1 or abs(height - 841.89) > 0.1:
        raise ValueError("Unexpected paper size")
    urls, links = [], []
    for annotation in page.get("/Annots", []):
        a = annotation.get_object()
        x0, y0, x1, y1 = map(float, a["/Rect"])
        if not (a["/Subtype"] == "/Link" and 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Malformed link")
        if "/A" in a:
            action = a["/A"]
            url = action.get("/URI", "")
            parts = urlsplit(url)
            if action["/S"] != "/URI" or parts.scheme != "https" or not parts.netloc:
                raise ValueError("Unexpected link action")
            urls.append(url)
        else:
            target = a["/Dest"]
            if target[1] != "/Fit" or target[0].idnum not in pages:
                raise ValueError("Missing internal page")
            links.append(pages[target[0].idnum])
    return links, urls


def check(file):
    doc = PdfReader(file, strict=True)
    pages = {p.indirect_reference.idnum: i for i, p in enumerate(doc.pages)}
    n = len(pages)
    if not n or len(doc.outline) != n:
        raise ValueError("Every page needs a bookmark")
    links, urls, fonts, words, targets = 0, set(), set(), 0, set()
    for i, (p, mark) in enumerate(zip(doc.pages, doc.outline, strict=True)):
        if doc.get_destination_page_number(mark) != i:
            raise ValueError("Bookmark goes to the wrong page")
        s = p.extract_text()
        if (
            len(s) < 140
            or "VECTORAI" not in s
            or any(t in s for t in ("\ufffd", "\x00", "/Users/", "localhost", "TODO", "FIXME"))
        ):
            raise ValueError(f"{file.name}, page {i + 1}, invalid text")
        words += len(s.split())
        for font in p["/Resources"]["/Font"].values():
            f = font.get_object()
            # ReportLab inserts an initial, unused Helvetica text state.
            if f["/BaseFont"] != "/Helvetica":
                if "/ToUnicode" not in f or "/FontFile2" not in f["/FontDescriptor"]:
                    raise ValueError("Missing font or text mapping")
                fonts.add(f["/BaseFont"])
        internal, external = checked_links(doc, p, pages)
        links += len(internal) + len(external)
        targets.update(internal)
        urls.update(external)
        if n > 2 and (not internal or (i > 1 and 1 not in internal)):
            raise ValueError(f"No link to contents on page {i + 1}")
    if n > 2 and (len(targets) != n or len(urls) < 10):
        raise ValueError("Index or sources incomplete")
    if len(fonts) < 4:
        raise ValueError("Unexpected typography")
    print(
        file.name,
        "pages",
        n,
        "words",
        words,
        "links",
        links,
        "destinations",
        len(targets),
        "external URLs",
        len(urls),
        "embedded fonts",
        len(fonts),
        hashlib.sha256(file.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    for name in ("Vectorai-Checkpoint", "Vectorai-Research"):
        check(HOME / (name + ".pdf"))
