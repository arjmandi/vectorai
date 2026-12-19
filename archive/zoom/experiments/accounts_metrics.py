"""ROUGE F1 and literal token accounting. Keep expert texts and predictions out of the results."""

from collections import Counter
from functools import lru_cache

from rapidfuzz.distance import LCSseq

from src.accounts import WORDS


@lru_cache(maxsize=1)
def porter():
    from nltk.stem.porter import PorterStemmer

    return PorterStemmer()


@lru_cache(maxsize=200000)
def stem(x):
    return porter().stem(x) if len(x) > 3 else x


def normalize(text, stems=False):
    a = WORDS.findall(text.lower())
    return tuple(map(stem, a)) if stems else tuple(a)


def overlap(a, b):
    if not a or not b:
        return 0.0
    return 2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))


def rouge(a, b):
    if not a or not b:
        return 0.0
    return 2 * LCSseq.similarity(a, b) / (len(a) + len(b))


def calc(output, target):
    values = []
    for stems in [False, True]:
        a = normalize(output, stems)
        b = normalize(target, stems)
        values.extend(
            [
                overlap(a, b),
                overlap(list(zip(a, a[1:], strict=False)), list(zip(b, b[1:], strict=False))),
                rouge(a, b),
            ]
        )
    a, b = normalize(output), normalize(target)
    num = [x for x in a if x.isnumeric()]
    want = [x for x in b if x.isnumeric()]
    shared = sum((Counter(num) & Counter(want)).values())

    def dates(x):
        return [z for z in x if len(z) == 4 and "1800" <= z <= "2099"]

    years = sum((Counter(dates(num)) & Counter(dates(want))).values())
    return [*values, shared, len(num), len(want), years, len(dates(num)), len(dates(want))]
