"""Inspect a document's saved credit with an optional, restrictive grammar."""

import argparse
import re

from .fact_compact import Book

BAD = re.compile(
    r"\b(no|not|never|false|correction|might|could|may|rumou?r|allegedly|reportedly|"
    r"or|neither|wrong|instead|disputed|actually|incorrect|mistake|denied)\b",
    re.I,
)
NAME = r"([^\W\d_]+(?: [^\W\d_]+){1,3})"
ACTIVE = {"director": "directed by", "producer": "produced by", "composer": "score was written by"}


def name_ok(s):
    return all(
        w.isalpha() and w[0].isupper() and w.lower() not in ("and", "by", "or") for w in s.split()
    )


def credit(t, lines, role):
    """Recognize a small positive syntax. This recognizer cannot establish truth."""
    if role not in ACTIVE or not t or any(BAD.search(s) for s in lines):
        return None
    joined = "\n".join(lines)
    if joined.lower().count(ACTIVE[role]) != 1:
        return None
    target = re.escape(t)
    intro = r"(?:was |is an? (?:\d{4} )?(?:[a-z]+ ){0,3}film )"
    for j, s in enumerate(lines):
        anchored = j and lines[0].startswith(t + " ")
        if role == "composer":
            if not anchored:
                continue
            prefix = "The "
        else:
            title = rf"(?:{target}|The film)" if anchored else target
            prefix = title + " " + intro
            if role == "director":
                prefix += rf"(?:produced by {NAME} and )?"
        match = re.fullmatch(prefix + ACTIVE[role] + " " + NAME + r"\.", s)
        if match and all(x is None or name_ok(x) for x in match.groups()):
            x, y = match.span(match.lastindex)
            return j, x, y, s[x:y]
    return None


def read(item, roles, role):
    if role not in roles:
        raise KeyError("Unsupported role")
    proposal = item.quote(roles.index(role))
    explicit = credit(item.title, item.lines, role)
    return proposal, explicit, proposal if proposal == explicit else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("article", help="Exact title or hexadecimal digest")
    parser.add_argument("role")
    parser.add_argument("--view", choices=("phrase", "sentence", "source"), default="sentence")
    args = parser.parse_args()
    with Book(args.archive) as b:
        if args.role not in b.roles:
            parser.error("Unknown property. Check the list using src.fact_compact.")
        if re.fullmatch("[0-9a-fA-F]{64}", args.article):
            h = args.article
        else:
            found = [h for t, h in b.titles() if t == args.article]
            if len(found) != 1:
                parser.error("Use a unique title or a digest from src.fact_compact titles.")
            h = found[0]
        try:
            item = b.locate(h)
        except KeyError:
            parser.error("Unknown digest.")
        model, grammar, accept = read(item, b.roles, args.role)
        print(item.title, "·", args.role)
        print("Saved proposal only    ", model[-1] if model else "none")
        print("Simple credit pattern  ", grammar[-1] if grammar else "no match")
        print("Decision               ", "show" if accept else "withhold")
        if accept:
            j, x, y, s = accept
            print(f"{s} · sentence {j + 1}, characters [{x}, {y})")
            if args.view == "sentence":
                print(item.lines[j])
        if args.view == "source":
            print(*item.lines, sep="\n")
        print("This checks one narrow wording pattern. It cannot verify truth.")


if __name__ == "__main__":
    main()
