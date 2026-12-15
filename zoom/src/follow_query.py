"""A typed one-edge query, a chain or a comparison over named chains.

This compiler receives the question, visible article table and training grammar.
It does not see either earlier answers or labels of the query being compiled.
"""

import re
from dataclasses import dataclass, replace

from .fact_codec import RELATIONS
from .fact_labels import mask_question
from .fact_queries import SLOT, Frame

NAMES = {
    "award received": "awards?(?: received)?|prizes?(?: received)?",
    "cause of death": "cause of death|die of|die from|died from",
    "child": "children|son|daughter|sons|daughters|child",
    "composer": "composers?|composed|compose|music by|wrote the music",
    "country": "country|countries",
    "country of citizenship": "country of citizenship|citizenship|nationality",
    "country of origin": "country of origin|originating country",
    "creator": "creators?|created|create|invented|inventor",
    "date of birth": "date of birth|birth date|birthday|when .*born|year .*born",
    "date of death": "date of death|death date|when .*die|year .*die|when .*died",
    "director": "directors?|directed|direct|directing|filmmaker",
    "doctoral advisor": "doctoral advis[oe]r|phd advis[oe]r|doctoral supervisor",
    "editor": "editors?|edited|edit",
    "educated at": "educated at|educated|studied|study|university .*attend|school .*attend",
    "employer": "employers?|employed|employ|work for|worked for",
    "father": "father|dad",
    "founded by": "founders?|founded|found|co founded|established|establish",
    "has part": "has part|part of|parts of|includes?",
    "inception": "inception|founding date|when .*founded|when .*established",
    "manufacturer": "manufacturers?|manufactured|manufacture|made|make",
    "mother": "mother|mom|mum",
    "occupation": "professions?|occupations?|job|work as",
    "performer": "performers?|performed|perform|sang|sing|singers?|recorded|recording artist",
    "place of birth": "birth ?place|place of birth|where .*born",
    "place of burial": "burial (?:place|site)|place of burial|where .*buried|buried",
    "place of death": "place of death|death place|where .*die|where .*died",
    "place of detention": "place of detention|where .*detained|imprisoned",
    "presenter": "presenters?|presented|hosted|host",
    "producer": "producers?|produced|produce",
    "publication date": "publication date|release date|when .*published|when .*released|when .*came out",
    "publisher": "publishers?|published|publish",
    "sibling": "brothers?|sisters?|siblings?",
    "spouse": "husbands?|wives|wife|spouses?|married|partner|marry",
    "student of": "student of|teachers?|taught|mentor|study under|studied under",
}
if set(NAMES) != set(RELATIONS):
    raise ValueError("Answer alphabet and writer channels disagree")
WORDS = {r: re.compile(r"\b(?:" + expr + r")\b") for r, expr in NAMES.items()}
COMPARISON = re.compile(
    r"\b(?:or|same|different|earlier|later|first|last|after|before|younger|older"
    r"|longer|shorter|more|less|fewer|both|either|neither|than|newer|oldest|youngest)\b"
)
CHANGES = (
    ("different", "same"),
    ("distinct", "same"),
    ("not the same", "the same"),
    ("not from the same", "from the same"),
    ("not share", "share"),
    ("not have", "have"),
    ("unlike", "like"),
    ("other than", "same as"),
    ("earlier", "later"),
    ("before", "after"),
    ("first", "last"),
    ("older", "younger"),
    ("newer", "older"),
    ("oldest", "youngest"),
    ("earliest", "latest"),
    ("longer", "shorter"),
    ("more", "fewer"),
    ("more", "less"),
    ("greater", "smaller"),
    ("most", "fewest"),
    ("higher", "lower"),
    ("greater", "lesser"),
)
OPPOSITES = [
    (re.compile(r"\b" + x + r"\b"), y)
    for left, right in CHANGES
    for x, y in ((left, right), (right, left))
]
NEG = re.compile(r"\b(?:differ(?:s|ent)?|distinct|unlike|not|opposite)\b|n['’]t\b")
FEWER = re.compile(r"\b(?:less|lesser|lower|fewer|fewest|smaller|narrower|least)\b")
TEMPORAL_LATER = re.compile(
    r"\b(?:younger|youngest|newer|newest|after|later|latest|last|recent|recently)\b"
)
TEMPORAL_EARLY = re.compile(r"\b(?:older|oldest|before|earlier|earliest|first|sooner)\b")
NOUN = re.compile(
    r"\b(?:directors|producers|professions|occupations|scope of profession|numbers? of)\b"
)


def normalized(text):
    return " ".join(re.sub(r"[^\w\x01]+", " ", text.lower()).split())


def single(text):
    """Only exactly one explicit relation. Avoid consuming a second clause."""
    s = normalized(text)
    if s.count(SLOT) != 1 or COMPARISON.search(s):
        return ""
    found = []
    for role, pattern in WORDS.items():
        matches = list(pattern.finditer(s))
        if len(matches) > 1:
            return ""
        if matches:
            found.append((role, matches[0].span()))
    chosen = [
        r
        for r, (a, b) in found
        if not any(x <= a and b <= y and (x, y) != (a, b) for _, (x, y) in found)
    ]
    if len(chosen) != 1:
        return ""
    role = chosen[0]
    if "when" in s.split() and role not in (
        "date of birth",
        "date of death",
        "publication date",
        "inception",
    ):
        return ""
    if "where" in s.split() and not (role.startswith("place of ") or role == "educated at"):
        return ""
    remainder = set(WORDS[role].sub(" ", s.replace(SLOT, " entity ")).split())
    allowed = set(
        "entity a an and the of for by to in at from as on is are was were do did does "
        "has had have who whose whom when where what which name named actor actress person "
        "movie film work novel book song show tv series album character place year date "
        "called known s that this it please tell give find identify me".split()
    )
    return role if remainder <= allowed else ""


def anchors(question, titles):
    text = question.lower()
    # Longest first. A short name embedded in another word is not a request for that title.
    selected = sorted((t for t in titles if t and t.lower() in text), key=lambda t: (-len(t), t))
    kept = []
    for key in selected:
        p = r"(?<!\w)" + re.escape(key.lower()) + r"(?!\w)"
        if re.search(p, text):
            kept.append(key)
            text = re.sub(p, " " + SLOT + " ", text, count=1)
    return " ".join(text.split()), tuple(sorted(kept))


@dataclass(frozen=True)
class Query:
    frame: Frame
    operation: str
    lookup: str
    source: str

    @property
    def leaf(self):
        return self.operation == "leaf"

    @property
    def compare(self):
        return (
            self.frame.count in (2, 4)
            and len(self.frame.named) == 2
            and self.operation != "unknown"
        )


def meaning(s):
    if re.search(
        r"\blive(?:s|d)? (?:for )?(?:a )?(?:longer|shorter)\b|life ?span|longer life|shorter life|older (?:at|when)|age (?:at|when)",
        s,
    ):
        return "shorter" if "shorter" in s else "longer"
    if NEG.search(s):
        return "different"
    if "same" in s or s.startswith(
        ("do ", "does ", "are ", "were ", "did ", "is ", "was ", "have ", "has ")
    ):
        return "same"
    if NOUN.search(s):
        return "fewer" if FEWER.search(s) else "more"
    if TEMPORAL_LATER.search(s):
        return "later"
    if TEMPORAL_EARLY.search(s):
        return "earlier"
    return "unknown"


def compile_query(question, table, grammar):
    old = grammar.match(question, table)
    # Previously recognized requests already have a semantic path.
    if old.count:
        op = meaning(old.form) if len(old.named) == 2 else "word"
        return Query(old, op, question, "known")
    raw, names = anchors(question, table)
    if len(names) == 1 and (role := single(raw)):
        frame = Frame(names, 1, role, "", 0, 0, raw)
        return Query(frame, "leaf", question, "new")
    if len(names) == 2:
        op = meaning(raw)
        if op != "unknown":
            order = sorted(names, key=lambda t: question.lower().find(t.lower()))
            # Modify only the operation in the masked question, never a title.
            mask, _ = mask_question(question, names)
            if mask.count(SLOT) == 2:
                for pattern, replacement in OPPOSITES:
                    if not pattern.search(mask):
                        continue
                    v = pattern.sub(replacement, mask, count=1)
                    for name in order:
                        v = v.replace(SLOT, name, 1)
                    f = grammar.match(v, table)
                    if f.count in (2, 4) and f.named == names:
                        return Query(replace(f, form=mask), op, v, "opposite")
    return Query(old, "unknown", question, "fallback")
