"""Verify the frozen SHA-256 files and local Markdown references, using only Python."""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import publication

ROOT = Path(__file__).resolve().parents[1]
OPTIONAL = {
    "PAPER-MEANING-MODEL.sha256": "tmp/sentencecheck/",
    "WIDTHS-READY.sha256": "tmp/widths/",
    "CARRIERS-READY.sha256": "tmp/carriers/",
    "CARRIERS-DEV.sha256": "tmp/carriers/",
    "CARRIERS-ENCODE.sha256": "tmp/carriers/",
    "COMPASS-PILOT.sha256": "tmp/compass/",
    "COMPASS-READY.sha256": "tmp/compass/",
    "BEARINGS-RANKS.sha256": "tmp/bearings/",
    "RAYS-READY.sha256": "tmp/rays/",
    "TANGENTS-READY.sha256": "tmp/tangent/",
    "TANGENTS-PINS-READY.sha256": "tmp/tangent/pins/",
    "ENUMERATION-ANSWERS.sha256": "tmp/enumerate/",
    "ENUMERATION-COPY.sha256": "tmp/enumerate/",
    "ENUMERATION-ENDS.sha256": "tmp/enumerate/",
    "ENUMERATION-CHAIN.sha256": "tmp/enumerate/",
    "ENUMERATION-BIO.sha256": "tmp/enumerate/",
    "OCCLUSION-TEST-FIELD.sha256": "tmp/atlas-doc/omit_test/",
    "OCCLUSION-TEST-WRITE.sha256": "tmp/atlas-doc/omit_test/",
    "EDGES-FIT.sha256": "tmp/atlas-doc/",
    "EDGES-FIXED.sha256": "tmp/atlas-doc/",
    "EDGES-INPUT.sha256": "tmp/atlas-doc/",
    "EDGES-MARGINS.sha256": "tmp/atlas-doc/",
    "EDGES-READY.sha256": "tmp/atlas-doc/",
    "EDGES-TRANSFER.sha256": "tmp/atlas-doc/",
    "OCCLUSION-CURVE.sha256": "tmp/atlas-doc/omit_dev/",
    "OCCLUSION-DEV.sha256": "tmp/atlas-doc/omit_dev/",
    "OCCLUSION-READY.sha256": "tmp/atlas-doc/",
    "PLURAL-FROZEN.sha256": "tmp/absence/",
    "PLURAL-INPUT.sha256": "tmp/absence/",
    "CLAUSES_NIKO.sha256": "tmp/clauses/bert/",
    "RACE_CHECKPOINT.sha256": "tmp/hop/volumes/race/",
    "FINISH-LEAN-WEIGHTS.sha256": "tmp/finish/lean-base/",
}
ENTRY = re.compile(r"([0-9a-f]{64}) [ *](.+)")
LINK = re.compile(r"!?\[[^\]\n]*?\]\(\s*(<[^>\n]*>|(?:[^\s()]|\([^()\n]*\))+)(?:\s+\"[^\"]*\")?\)")
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
ANCHOR = re.compile('<a (?:id|name)="([^"]+)"')


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def within(path, root):
    return path.resolve().is_relative_to(root.resolve())


def check_manifests(root=ROOT, downloads=False):
    base = root.parent
    files, skipped = {}, collections.Counter()
    errors = []
    count = 0
    try:
        local = publication.read(root / publication.NAME)
    except ValueError as exc:
        return [f"Invalid local inventory: {exc}"]
    consulted = set()
    manifests = sorted(root.glob("*.sha256"))
    if not manifests:
        errors.append("No study manifests")
    for manifest in manifests:
        lines = manifest.read_text(encoding="utf-8").splitlines()
        if not lines:
            errors.append(f"{manifest.name} is empty")
        for i, line in enumerate(lines, start=1):
            ident = f"{manifest.name}:{i}"
            entry = ENTRY.fullmatch(line)
            if entry is None:
                errors.append(f"{ident} invalid checksum record")
                continue
            expected, rel = entry.groups()
            count += 1
            path = root / rel
            if Path(rel).is_absolute() or not within(path, base):
                errors.append(f"{ident} outside repository: {rel}")
                continue
            if rel in local:
                consulted.add(rel)
                if expected != local[rel]["sha256"]:
                    errors.append(f"{ident} local inventory hash mismatch: {rel}")
                    continue
                if not downloads and not path.exists():
                    skipped[publication.NAME] += 1
                    continue
                if path.exists() and path.stat().st_size != int(local[rel]["size"]):
                    errors.append(f"{ident} incorrect file size: {rel}")
                    continue
            if not downloads and manifest.name in OPTIONAL:
                prefix = OPTIONAL[manifest.name]
                if rel.startswith(prefix) and within(path, root / prefix):
                    skipped[manifest.name] += 1
                    continue
            if not path.is_file():
                errors.append(f"{ident} missing: {rel}")
                continue
            if path not in files:
                files[path] = digest(path)
            if files[path] != expected:
                errors.append(f"{ident} checksum mismatch: {rel}")
    for k in sorted(local.keys() - consulted):
        errors.append(f"Unreferenced local artifact: {k}")
    print(
        f"{len(manifests):,} manifests, {count:,} references, "
        f"{len(files):,} distinct files checked, {sum(skipped.values())} optional references excluded"
    )
    for k in sorted(skipped):
        print(f"  {k} ({skipped[k]} files, include with --downloads)")
    return errors


def prose(text):
    fence = None
    for i, s in enumerate(text.splitlines(), start=1):
        block = re.match(r"^ {0,3}([~]{3,}|[\x60]{3,})", s)
        if block:
            marker = block[1]
            if fence is None:
                fence = marker
            elif marker.startswith(fence):
                fence = None
            continue
        if fence is None:
            yield i, s


def slug(name):
    """Approximate GitHub's visible heading ids, including duplicate suffixes."""
    name = LINK.sub(lambda t: t.group(0).split("]")[0].lstrip("!["), name)
    name = re.sub("<[^>]+>", "", name.lower())
    return "".join(
        "-" if c == " " else c for c in name if c in " -_" or unicodedata.category(c)[0] in "LMN"
    )


@functools.lru_cache(maxsize=1024)
def sections(path):
    found = set()
    for _, line in prose(path.read_text(encoding="utf-8")):
        found.update(ANCHOR.findall(line))
        header = HEADING.match(line)
        if header is not None:
            name = slug(header[1])
            candidate, index = name, 0
            while candidate in found:
                index += 1
                candidate = name + "-" + str(index)
            found.add(candidate)
    return found


def check_links(root=ROOT):
    sections.cache_clear()
    docs = sorted(root.glob("*.md")) + sorted((root / "evidence").rglob("*.md"))
    if not docs:
        return ["No study documents"]
    errors = []
    targets = set()
    anchors = 0
    count = 0
    for doc in docs:
        short = doc.relative_to(root)
        for i, s in prose(doc.read_text(encoding="utf-8")):
            for match in LINK.finditer(s):
                raw = match.group(1).strip("<>")
                u = urlsplit(raw)
                if u.scheme in {"http", "https", "mailto"}:
                    continue
                count += 1
                rel = unquote(u.path)
                frag = unquote(u.fragment)
                ident = f"{short}:{i}"
                target = (doc.parent / rel).resolve() if rel else doc
                if (
                    u.scheme
                    or u.netloc
                    or Path(rel).is_absolute()
                    or not within(target, root.parent)
                ):
                    errors.append(f"{ident} outside repository: {raw}")
                    continue
                targets.add(target)
                if not target.exists():
                    errors.append(f"{ident} missing target: {raw}")
                    continue
                if frag and target.suffix.lower() == ".md":
                    anchors += 1
                    if frag not in sections(target):
                        errors.append(f"{ident} missing heading: {raw}")
    print(
        f"{len(docs)} documents, {count:,} local links, {len(targets):,} targets, {anchors} anchors"
    )
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--downloads", action="store_true", help="require all model caches and local products"
    )
    parser.add_argument("--only", choices=["manifests", "links"], help="restrict the audit")
    args = parser.parse_args()
    errors = []
    if args.only != "links":
        errors.extend(check_manifests(downloads=args.downloads))
    if args.only != "manifests":
        errors.extend(check_links())
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(f"{len(errors)} errors")
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
