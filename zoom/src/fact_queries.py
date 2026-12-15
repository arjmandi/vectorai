"""Map a question to roles and named anchors from training surface forms alone."""

import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from .fact_codec import RELATIONS
from .fact_labels import mask_question
from .two_roles import ROLES, assign

SLOT = chr(1)
PEOPLE = re.compile(
    r"\b(?:born|died|actor|actress|politician|footballer|musician|singer)\b|\b\d{4}\s*[–−-]"
)
MOVIE = re.compile(r"\b(?:film|movie|animated|television|directed|series)\b")
TRANSLATE = dict(
    director="director",
    performer="performer",
    music="composer",
    publisher="publisher",
    parent_m="father",
    parent_f="mother",
    partner="spouse",
    child="child",
    sibling="sibling",
    born_place="place of birth",
    born_time="date of birth",
    death_place="place of death",
    death_time="date of death",
    death_cause="cause of death",
    country="country of citizenship",
    location="country",
    kin="father",
    age="date of birth",
    release="publication date",
    produced="producer",
    job="occupation",
    founded="inception",
    film_country="country of origin",
    award="award received",
    education="educated at",
    burial="place of burial",
    founder="founded by",
)


@dataclass(frozen=True)
class Frame:
    named: tuple
    count: int
    left: str
    right: str
    hits: int
    collisions: int
    form: str

    def channels(self, question, titles):
        default = assign(question, titles) if not self.count else ()
        output = []
        for i, t in enumerate(titles):
            label = (self.left if t in self.named else self.right) if self.count else ""
            if label not in RELATIONS:
                label = TRANSLATE.get(ROLES[(default or assign(question, titles))[i]], "country")
            output.append(label)
        return tuple(output)

    def edges(self, titles):
        names = set(self.named)
        return tuple(t for t in titles if t not in names)


def normalized_form(s):
    return " ".join(re.sub(r"[^\w\x01]+", " ", s.lower()).split())


def related(first, second, anchors, tables):
    people = movies = 0
    for t in anchors:
        intro = " ".join(tables[t][:2]).lower()
        people += int(bool(PEOPLE.search(intro)))
        movies += int(bool(MOVIE.search(intro)))
    return (people > movies) if first == "country of origin" else (movies > people)


class Forms:
    def __init__(self, examples):
        self.known = {}
        self.loose = defaultdict(list)
        for q, pairs in examples.items():
            rules = sorted([(int(v), int(k), a, b) for (k, a, b), v in pairs], reverse=True)
            self.known[q] = rules
            self.loose[normalized_form(q)].extend(rules)

    def match(self, question, table):
        q = question.lower()
        present = sorted([t for t in table if t and t.lower() in q], key=lambda t: (-len(t), t))
        available = []
        for size in (2, 1):
            for subset in combinations(present, size):
                text, named = mask_question(question, subset)
                if len(named) != size:
                    continue
                raw = text in self.known
                choices = self.known.get(text) or self.loose.get(normalized_form(text), ())
                if not choices:
                    continue
                ranked = sorted(choices, reverse=True)
                j = 0
                if len(ranked) > 1 and {x[2] for x in ranked[:2]} == {
                    "country of origin",
                    "country of citizenship",
                }:
                    j = int(related(ranked[0][2], ranked[1][2], named, table))
                support, k, a, b = ranked[j]
                if not ((k == len(named) and not b) or (k == 2 * len(named) and b)):
                    continue
                available.append((int(raw), sum(map(len, named)), support, k, a, b, named, text))
        if not available:
            s, n = mask_question(question, present)
            return Frame(n, 0, "", "", 0, 0, s)
        _, _, support, k, a, b, named, text = max(available)
        return Frame(named, k, a, b, support, len(available) - 1, text)
