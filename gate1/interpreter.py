"""Shared MiniLM-state decoder and deterministic bAbI interpreter.

This module never opens a corpus. A prefix is a count of statements, and all
indices returned in the optional proof trace are zero-based global positions.
"""

from typing import NamedTuple

import numpy as np

VERBS = ("place", "deny", "get", "drop", "give")
PEOPLE = ("Bill", "Daniel", "Fred", "Jeff", "John", "Mary", "Sandra")
ROOMS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
ITEMS = ("apple", "football", "milk")
RECIPIENTS = ("Bill", "Fred", "Jeff", "Mary")
FIELDS = (VERBS, PEOPLE, ROOMS, ITEMS, RECIPIENTS)


class Fact(NamedTuple):
    verb: str
    person: str
    room: str = ""
    item: str = ""
    recipient: str = ""


class Response(NamedTuple):
    answer: str = ""
    evidence: tuple = ()


def decode(states, reader):
    """Classify a hidden trajectory. The linear map is common across collections."""
    logits = states @ reader[:-1] + reader[-1]
    columns, first = [], 0
    for names in FIELDS:
        block = logits[:, first : first + len(names)]
        columns.append([names[i] for i in np.argmax(block, axis=1)])
        first += len(names)
    facts = []
    for verb, person, room, item, recipient in zip(*columns, strict=True):
        if verb in ("place", "deny"):
            facts.append(Fact(verb, person, room))
        else:
            facts.append(Fact(verb, person, "", item, recipient if verb == "give" else ""))
    return facts


def transfer(fact, query):
    """Match one binding. The query determines which role is missing."""
    match query:
        case ["What", "did", p, "give", "to", r] if (p, r) == (fact.person, fact.recipient):
            return fact.item
        case ["Who", "received", "the", o] if o == fact.item:
            return fact.recipient
        case ["Who", "did", p, "give", "the", o, "to"] if (p, o) == (fact.person, fact.item):
            return fact.recipient
        case ["Who", "gave", "the", o, "to", r] if (o, r) == (fact.item, fact.recipient):
            return fact.person
        case ["Who", "gave", "the", o] if o == fact.item:
            return fact.person
    return ""


def answer(facts, question, prefix):
    """Reason over decoded facts only. No story starts or evidence indices as input."""
    if not 0 <= prefix <= len(facts):
        raise ValueError("Invalid query coordinate")
    words = question.rstrip("?").split()
    if words[0] == "Is":
        name, room = words[1], words[-1]
        for i in range(prefix - 1, -1, -1):
            f = facts[i]
            if f.person == name and f.verb in ("place", "deny"):
                if f.verb == "deny" and f.room != room:
                    # Not in A does not entail not in B.
                    return Response()
                return Response("yes" if f.verb == "place" and f.room == room else "no", (i,))
    elif words[0] == "Where":
        for i in range(prefix - 1, -1, -1):
            f = facts[i]
            if f.item != words[-1] or f.verb not in ("get", "drop"):
                continue
            # A carried object follows its owner until dropped.
            end = i if f.verb == "drop" else prefix
            for j in range(end - 1, -1, -1):
                g = facts[j]
                if g.verb == "place" and g.person == f.person:
                    return Response(g.room, (i, j))
            return Response()
    elif words[0] in ("What", "Who"):
        for i in range(prefix - 1, -1, -1):
            f = facts[i]
            if f.verb == "give" and (word := transfer(f, words)):
                return Response(word, (i,))
    else:
        raise ValueError("Unknown question form")
    return Response()
