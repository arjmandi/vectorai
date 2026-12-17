"""Literal, nested challenge cases with identical word multisets and different true answers."""

import re
from collections import Counter
from dataclasses import dataclass

from .freesia import message
from .guten import WIDTHS, check

PEOPLE = (
    ("Rita", "Owen"),
    ("Anna", "Liam"),
    ("Iris", "Hugo"),
    ("Leo", "Jane"),
    ("Rose", "Jack"),
    ("Evan", "Emma"),
    ("Tina", "Mark"),
    ("Kate", "Paul"),
    ("Max", "Lily"),
    ("Nora", "James"),
    ("David", "Alice"),
    ("Grace", "Ben"),
)
ACTIONS = (
    ("deliver", "delivered", "letter"),
    ("open", "opened", "shop"),
    ("repair", "repaired", "clock"),
    ("paint", "painted", "fence"),
    ("visit", "visited", "museum"),
    ("buy", "bought", "ticket"),
)
PLACES = (
    ("York", "Bath"),
    ("Rome", "Paris"),
    ("Boston", "Denver"),
    ("Dublin", "Berlin"),
    ("London", "Oxford"),
    ("Sydney", "Perth"),
)
TYPES = ("actor", "negated", "binary", "place")
SIDES = (
    "The narrow path followed the old stone wall.",
    "The tawny dog rested beside the garden gate.",
    "Some pale flowers grew beside the wooden bench.",
    "A light breeze moved through the tall grass.",
    "The morning mist rose above the quiet stream.",
    "Three small birds flew across the open field.",
    "The village road curved around the distant hill.",
    "A dark cloud passed above the church tower.",
    "The river flowed beneath a low brick bridge.",
    "The last leaves fell from the apple tree.",
    "A small boat drifted near the far bank.",
    "The kitchen window looked across the empty yard.",
    "Some rain had fallen during the previous night.",
    "The gray cat slept near the warm stove.",
    "Fresh bread stood on the long kitchen table.",
    "A brass lamp hung above the front steps.",
    "Two white horses waited beside a narrow lane.",
    "The evening light faded behind the distant hills.",
    "Several small shells lay on the wet sand.",
    "A tall mast rose above the wooden dock.",
    "The wide porch faced the old town square.",
    "A cool shadow stretched across the stone floor.",
    "The barn stood beyond the green wheat field.",
    "A thin curtain moved in the west window.",
    "The soft sand showed a few animal tracks.",
    "A second path led toward the pine woods.",
)


@dataclass(frozen=True)
class Case:
    group: int
    action: int
    kind: str
    level: int
    version: int
    question: str
    target: str
    passage: str

    def request(self):
        return message(self.question, (self.passage,))


def pair(group, j, kind):
    check(kind in TYPES)
    a, b = PEOPLE[group]
    verb, past, obj = ACTIONS[j]
    names = [a, b] if (group + j) % 2 == 0 else [b, a]
    query = dict(
        actor=f"Who {past} the {obj}?",
        negated=f"Who did not {verb} the {obj}?",
        binary=f"Did {a} {verb} the {obj}?",
        place=f"In which city did {a} {verb} the {obj}?",
    )[kind]
    offset = (group * 6 + j) % len(SIDES)
    extra = SIDES[offset:] + SIDES[:offset]
    lead = "The weather was mild." if kind == "place" else "The sky was pale blue."
    first = group % 2
    for level, width in enumerate(WIDTHS):
        count = 4 + (width - 48) // 8
        pieces = []
        for t in (0, 1):
            affirmative = t ^ first
            if kind == "place":
                city = PLACES[j]
                text = [
                    f"{name} {past} the {obj} in {city[affirmative ^ (name == b)]}."
                    for name in names
                ]
                target = city[affirmative]
            else:
                acted = (a, b)[affirmative]
                text = [
                    f"{name} did " + ("" if name == acted else "not ") + f"{verb} the {obj}."
                    for name in names
                ]
                target = dict(
                    actor=acted, negated=(b, a)[affirmative], binary="yes" if acted == a else "no"
                )[kind]
            block = [lead, *extra[:4]]
            if (group + j) % 2:
                block = text + block
            else:
                block = block + text
            if (group // 2 + j) % 2:
                block = [*reversed(extra[4:count]), *block]
            else:
                block = [*block, *extra[4:count]]
            passage = " ".join(block)
            check(len(passage.split()) == width)
            row = Case(group, j, kind, level, t, query, target, passage)
            pieces.append(row)
        check(Counter(pieces[0].passage.split()) == Counter(pieces[1].passage.split()))
        check(pieces[0].target != pieces[1].target)
        yield tuple(pieces)


def parse(question, passage):
    """Pattern-only reference, independent of the hidden group, version, action and target."""
    if question.startswith("In which"):
        name, verb, obj = re.fullmatch(
            r"In which city did (\w+) (\w+) the (\w+)\?", question
        ).groups()
        past = next(p for v, p, _ in ACTIONS if v == verb)
        return re.search(rf"\b{name} {past} the {obj} in (\w+)\.", passage)[1]
    matches = re.findall(r"\b([A-Z]\w+) did (not )?(\w+) the (\w+)\.", passage)
    check(len(matches) == 2)
    if question.startswith("Did"):
        name, verb, obj = re.fullmatch(r"Did (\w+) (\w+) the (\w+)\?", question).groups()
        (neg,) = [bool(neg) for who, neg, v, w in matches if (who, v, w) == (name, verb, obj)]
        return "no" if neg else "yes"
    (who,) = [name for name, neg, v, w in matches if bool(neg) == (" not " in question)]
    return who


def cases():
    for g in range(len(PEOPLE)):
        for j in range(len(ACTIONS)):
            for kind in TYPES:
                previous = None
                for rows in pair(g, j, kind):
                    for row in rows:
                        check(parse(row.question, row.passage) == row.target)
                        if previous is not None:
                            check(previous[row.version].passage in row.passage)
                    previous = rows
                    yield rows
