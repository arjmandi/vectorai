"""A small source-linked answering language for typed questions."""

import re
from dataclasses import dataclass
from functools import lru_cache

import orjson
import zstandard as zstd

from .fact_integrate import Fixed, Measure, Ranked, pair, word
from .fact_labels import title_score
from .two_titles import PARENS, normalized

MONTH = {w: i + 1 for i, w in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
YEAR = re.compile(r"(?<!\d)(\d{3,4})(?!\d)")
DAY = re.compile(r"(?<!\d)([012]?\d|3[01])(?:st|nd|rd|th)?\b")
OPPOSITE = re.compile(r"\b(?:younger|later|latest|last|recently|newer|after)\b")
NUMBERS = re.compile(r"\b(?:directors|producers|scope of profession)\b")


@lru_cache(maxsize=16384)
def date(text):
    """Use a sortable (year, month, day) key. Unknown components are zero."""
    match = YEAR.search(text)
    if not match:
        return (0, 0, 0)
    y = int(match[1])
    if re.search(r"\bb\.?c\.?(?:e\.?)?\b", text, re.I):
        y = -y
    parts = re.findall("[a-z]+", text.lower())
    m = next((MONTH[v[:3]] for v in parts if v[:3] in MONTH), 0)
    if not m:
        iso = re.search(r"(\d{4})[./-](\d{1,2})[./-](\d{1,2})(?!\d)", text)
        if iso and int(iso[2]) <= 12 and int(iso[3]) <= 31:
            return y, int(iso[2]), int(iso[3])
    d = DAY.search(text)
    return y, m, int(d[1]) if m and d else 0


@dataclass
class Dictionary:
    subjects: dict
    entities: dict
    terms: dict

    @classmethod
    def load(cls, path):
        with zstd.open(path, "rb") as file:
            return cls(**orjson.loads(file.read()))

    def key(self, r, value):
        text = normalized(value).strip()
        label = self.entities.get(r, {}).get(text) or self.terms.get(text)
        return ("id", label) if label else ("surface", text)

    def subject(self, t, r):
        basic = (
            t
            if r in ("country", "country of origin", "publication date", "occupation")
            else PARENS.sub("", t).strip()
        )
        return self.subjects.get(t, basic)


@dataclass(frozen=True)
class Plan:
    rule: str
    left: tuple
    right: tuple

    @classmethod
    def resolve(cls, frame, parts, quotes, history=None):
        names = [i for i, a in enumerate(parts) if a.named]
        roots = tuple(sorted(names, key=lambda i: parts[i].name))
        rest = tuple(i for i in range(len(parts)) if i not in roots)
        q = frame.form
        if len(roots) == len(rest) == 1:
            return cls("word", roots, rest)
        if len(roots) != 2 or len(rest) not in (0, 2):
            return cls("unknown", (), ())
        if not rest:
            rest = roots
        else:

            def weight(i, j):
                a, b = parts[i], parts[j]
                text = quotes[i][3] if quotes[i] else ""
                quote = normalized(text)
                body = normalized(" ".join(b.lines[:2]))
                value = title_score(b.name, text) if quote.strip() else 0.0
                if quote.strip() and quote in body:
                    value += 4.0
                if history:
                    value += 8.0 * any(t == b.name for t, n in history.targets(a.name, a.role))
                    value += 4.0 * any(normalized(v) == quote for v, n in history.tags(b.name))
                if normalized(PARENS.sub("", b.name)) in normalized(" ".join(a.lines)):
                    value += 1.0
                return value

            def assignment(order):
                return sum(weight(i, j) for i, j in zip(roots, order, strict=True))

            if assignment(rest[::-1]) > assignment(rest):
                rest = rest[::-1]
        if "same" in q or q.startswith(("does ", "do ", "are ", "did ", "were ")):
            rule = "same"
        elif NUMBERS.search(q):
            rule = "number"
        else:
            rule = "later" if OPPOSITE.search(q) else "earlier"
        return cls(rule, roots, rest)

    def binary(self, result, parts):
        if self.rule == "same":
            return "yes" if result else "no"
        return parts[self.left[0 if result else 1]].name

    def apply(self, parts, quotes, dictionary):
        if self.rule == "unknown":
            return ""
        args = [quotes[i] for i in self.right]
        if any(s is None for s in args):
            return ""
        if self.rule == "word":
            return args[0][3]
        x, y = [q[3] for q in args]
        if self.rule == "same":
            a, b = [parts[i] for i in self.right]
            result = dictionary.key(a.role, x) == dictionary.key(b.role, y)
        elif self.rule == "earlier":
            result = date(x) <= date(y)
        elif self.rule == "later":
            result = date(x) >= date(y)
        elif self.rule == "number":
            counts = []
            for j, item in zip(self.right, args, strict=True):
                text = parts[j].lines[item[0]].lower()
                counts.append(len(re.findall(r"\band\b|[,;/&]", text)))
            result = counts[0] >= counts[1]
        else:
            raise ValueError(self.rule)
        return self.binary(result, parts)


def statements(parts, quotes, dictionary):
    out = []
    for a, q in zip(parts, quotes, strict=True):
        if q is None:
            continue
        j, p, h, v = q
        if not 0 <= p < h <= len(a.lines[j]) or a.lines[j][p:h] != v:
            raise ValueError("Non-source evidence")
        out.append((dictionary.subject(a.name, a.role), a.role, v))
    return tuple(out)


def observe(table, parts, plan, dictionary, fixed=None, **kwargs):
    choices = []
    for i in plan.right:
        a = parts[i]
        if not fixed or not fixed[i]:
            source, raw = table.get(a.h, a.role)
            if not (source.line >= 0).any():
                return None
            m = Ranked(source, a.lines, raw, **kwargs)
        else:
            m = Fixed(fixed[i])
        if plan.rule == "word":

            def code(x):
                return " ".join(x.lower().split())
        elif plan.rule == "same":

            def code(x, r=a.role):
                return dictionary.key(r, x)
        else:
            code = date
        choices.append(Measure(m, code))
    return choices


def compare(
    table,
    parts,
    quotes,
    plan,
    dictionary,
    fixed=None,
    width=30,
    temperature=1.0,
    full=False,
    tight=True,
    parallel=False,
):
    if plan.rule in ("number", "unknown"):
        return plan.apply(parts, quotes, dictionary), None, quotes
    items = observe(table, parts, plan, dictionary, fixed, width=width, temperature=temperature)
    if not items:
        return "", None, quotes
    if plan.rule == "word":
        result = word(items[0], full)
        output = items[0].examples[result.answer]
        changes = list(quotes)
        changes[plan.right[0]] = output
        return output[3], result, tuple(changes)
    metric = pair(*items, plan.rule, full, tight, parallel)
    return plan.binary(metric.answer, parts), metric, quotes
