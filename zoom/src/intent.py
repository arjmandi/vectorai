"""Resolve an explicit question before deciding whether an earlier proof can answer it.

A single named property may also have an indirect proof. Do not equate how the
property was previously reached with what the user asked for. The comparison
grammar is induced from original training frames, without questions from a test set.
"""

import re
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache

from rapidfuzz.fuzz import ratio

from .fact_queries import SLOT, Frame
from .follow_query import WORDS, Query, anchors, compile_query, meaning, normalized, single
from .two_titles import PARENS
from .two_titles import normalized as name_key

PROPERTY = re.compile(
    r"^(?:who|what|which) (?:(?:is|are|was|were) )?(?:(?:the|a|an) )?"
    r"([a-z ]{2,38}?) of (.+)$"
)
PUBLISHED = re.compile(
    r"^which (?:company|organization|business|publisher) (published|made|produced|released) (.+)$"
)
RANK = re.compile(
    r"\b(?:earlier|later|first|last|oldest|youngest|older|younger|earliest|latest|before|after"
    r"|newer|newest|sooner|more recently|most recently|least recently)\b"
)
EQUALITY = re.compile(
    r"\b(?:the same|same|different|distinct|not the same|not from the same|not have the same|"
    r"not share the same)\b"
)
TIME = re.compile(r"\b(?:longer|shorter)\b")
FILLERS = re.compile(r"\b(?:the|a|an|two|both|either|of these|which of|out of)\b")
NOUN_FORMS = {
    "countries": "country",
    "nationalities": "nationality",
    "locations": "location",
    "films": "film",
    "movies": "film",
    "movie": "film",
    "directors": "director",
    "producers": "producer",
}
POLARITY = re.compile(r"\b(?:not|different|distinct|unlike|except|unless|neither)\b|n['’]t\b")
BINARY = re.compile(r"\b(?:or|than)\b")


def comparison_key(form):
    form = normalized(form)
    if form.count(SLOT) != 2:
        return ""
    form = EQUALITY.sub(" equal ", form)
    form = TIME.sub(" length ", form)
    form = RANK.sub(" order ", form)
    form = FILLERS.sub(" ", form)
    return " ".join(NOUN_FORMS.get(t, t) for t in form.split())


@lru_cache(maxsize=4)
def alternatives(forms):
    result = defaultdict(list)
    for s, rules in forms.known.items():
        key = comparison_key(s)
        if key:
            result[key].append((sum(n for n, *_ in rules), s))
    return {k: tuple(sorted(v, reverse=True)) for k, v in result.items()}


def sign(s):
    if TIME.search(s) or POLARITY.search(s) or "same" in s:
        return meaning(s)
    if BINARY.search(s) and RANK.search(s):
        return (
            "earlier"
            if RANK.search(s)[0]
            in {
                "earlier",
                "first",
                "oldest",
                "older",
                "earliest",
                "before",
                "sooner",
                "least recently",
            }
            else "later"
        )
    return meaning(s)


def split_question(question):
    """Recognize only a complete property phrase. 'Father of the director' has two levels."""
    s = normalized(question)
    match = PROPERTY.fullmatch(s)
    if match:
        which, who = match.groups()
        phrase = which + " of " + who
        cuts = [p.start() for p in re.finditer(r" of ", phrase)]
        for offset in reversed(cuts):
            term, other = phrase[:offset], phrase[offset + 4 :]
            roles = [k for k, pattern in WORDS.items() if pattern.fullmatch(term)]
            if len(roles) == 1:
                return roles[0], other
    match = PUBLISHED.fullmatch(s)
    if match:
        verb, who = match.groups()
        return {
            "published": "publisher",
            "released": "publisher",
            "made": "manufacturer",
            "produced": "producer",
        }[verb], who
    return "", ""


def lexical(text):
    return name_key(text).strip()


def match_name(text, title, lines, registry):
    q = lexical(text)
    if not q:
        return 0
    header = lexical(title)
    short = lexical(PARENS.sub("", title))
    if q == header:
        return 100
    if q == short:
        return 98
    if any(lexical(t) == q for t, n in registry.tags(title)):
        return 97
    if min(len(q), len(header)) < 3 or not lines:
        return 0
    if re.search(
        r"\b(?:of (?:the |a |an )?|s )(?:father|mother|child|spouse|director|wife|husband)\b", q
    ):
        return 0
    if any(pattern.match(q) for pattern in WORDS.values()) and " of " in q:
        return 0
    prefix = lexical(" ".join(lines)[:230])
    if prefix == q or prefix.startswith(q + " "):
        return 96
    # Inexact evidence must come from the title or the introductory name.
    overlap = set(q.split()) & set(short.split())
    if not overlap:
        return 0
    if max(len(w) for w in overlap) <= 2:
        return 0
    if " " + q + " " in " " + prefix + " ":
        return 91
    if q.removeprefix("the ") == short.removeprefix("the "):
        return 95
    sim = ratio(short, q)
    return 0 if sim < 74 else min(89, sim)


def identify(text, table, registry):
    opts = sorted(
        ((match_name(text, t, lines, registry), t) for t, lines in table.items()), reverse=True
    )
    if not opts:
        return ""
    a, b = opts[0][0], opts[1][0] if len(opts) > 1 else 0
    if a < 74 or a <= b or (a < 96 and a - b < 6):
        return ""
    return opts[0][1]


def resolve(question, table, forms, registry):
    """Return a query whose frame has been bound to visible article titles."""
    role, subject = split_question(question)
    if role and (title := identify(subject, table, registry)):
        label = "title" if lexical(title) == lexical(subject) else "alias"
        return Query(Frame((title,), 1, role, "", 0, 0, SLOT), "leaf", question, label)

    direct = compile_query(question, table, forms)
    if direct.leaf or direct.frame.count:
        if len(direct.frame.named) == 2:
            return replace(direct, operation=sign(direct.frame.form))
        return direct
    raw, names = anchors(question, table)
    if len(names) == 1:
        role = single(raw)
        if role:
            return Query(Frame(names, 1, role, "", 0, 0, raw), "leaf", question, "simple")
    if len(names) == 2 and (op := sign(raw)) != "unknown":
        order = sorted(names, key=lambda t: question.lower().find(t.lower()))
        # Match the role, root count and relation path of a training instruction
        # while interpreting the user's requested operation on those operands.
        for _, pattern in alternatives(forms).get(comparison_key(raw), ()):
            exemplar = pattern
            for t in order:
                exemplar = exemplar.replace(SLOT, t, 1)
            f = forms.match(exemplar, table)
            if f.count in (2, 4) and f.named == names:
                return Query(replace(f, form=raw), op, exemplar, "general")
    return direct
