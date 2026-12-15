"""Frozen rendering and grading for a question about a sentence."""

import string
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

HOME = Path(__file__).resolve().parents[1] / "tmp" / "absence"
REMOVE = str.maketrans("", "", string.punctuation)
STOP = {"the", "a", "an", "and", ""}


def clean(text):
    return " ".join(text.casefold().split())


def signature(t):
    return sha256(clean(t).encode()).hexdigest()


def bucket(t):
    v = int(signature(t), 16) % 100
    return "fit" if v < 80 else ("check" if v < 90 else "select")


def norm(s):
    return tuple(w for t in s.strip().lower().split() if (w := t.translate(REMOVE)) not in STOP)


def simple(s):
    return set(norm(s))


@dataclass(frozen=True)
class Request:
    title: str
    sentence: str
    question: str


@dataclass(frozen=True)
class Example:
    relation: str
    template: str
    title: str
    text: str
    answers: tuple

    @classmethod
    def parse(cls, raw):
        if isinstance(raw, bytes):
            raw = raw.decode()
        name, pattern, subject, s, *ys = raw.strip().split("\t")
        return cls(name, pattern, subject, s, tuple(ys))

    def request(self):
        return Request(self.title, self.text, self.template.replace("XXX", self.title))

    def coordinate(self):
        return self.title, self.text, self.relation


def truth(gold):
    return set().union(*(simple(s) for s in gold))


def flags(gold, answer):
    a = truth(gold)
    b = simple(answer)
    yes = bool(a)
    responded = bool(b)
    correct = a == b
    return int(yes and correct), int(not yes and correct), int(responded), int(yes)


def measure(tp, tn, given, real, n):
    if not n:
        raise ValueError("An evaluation cannot be empty")
    return dict(
        precision=tp / given if given else 0.0,
        recall=tp / real if real else 0.0,
        f1=2 * tp / (given + real) if given + real else 0.0,
        tnr=tn / (n - real) if n > real else 0.0,
        failures=n - real - tn,
        em=(tp + tn) / n,
        returned=given,
        positives=real,
        correct=tp,
        withheld=n - given,
        negatives=n - real,
    )


def ordered(gold, prediction):
    """All tokens in the answer, in reference-list order, without deletion of connectors."""
    return clean(" ".join(gold)) == clean(prediction)
