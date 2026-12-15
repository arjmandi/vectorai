"""A deliberately narrow grammar. Unknown statements force abstention."""

import re
from dataclasses import dataclass

GIVE = re.compile(
    r"(?P<agent>[A-Z][a-z]+) (?P<verb>gave|did not give) (?:the|her new|his new) (?P<item>[a-z]+) to (?P<recipient>[A-Z][a-z]+) at the (?P<site>[a-z]+)\."
)
PASSIVE = re.compile(
    r"The (?P<item>[a-z]+) was (?P<not>not )?given to (?P<recipient>[A-Z][a-z]+) by (?P<agent>[A-Z][a-z]+) at the (?P<site>[a-z]+)\."
)
RULE = re.compile(
    r"(?P<day>Usually|On Monday|On Tuesday|On Wednesday|On Thursday|On Friday), the (?P<site>[a-z]+) is (?P<state>open|closed) to (?P<group>[a-z]+)\."
)


@dataclass(frozen=True)
class Fact:
    key: tuple
    value: str
    offset: tuple[int, int]
    origin: tuple[int, int]


def compile_rules(record):
    """Compile role, polarity and scope. No attempt to parse unrestricted language."""
    facts = []
    recognized = 0
    for m in re.finditer(r"[^.]+\.", record):
        raw = m.group()
        start = m.start() + len(raw) - len(raw.lstrip())
        text = raw.strip()

        def add(key, group, match, start=start, m=m):
            a, b = match.span(group)
            facts.append(Fact(key, match[group], (a + start, b + start), (start, m.end())))

        if (v := GIVE.fullmatch(text)) or (v := PASSIVE.fullmatch(text)):
            positive = (
                v.groupdict().get("verb") != "did not give" and v.groupdict().get("not") is None
            )
            if positive:
                for key in ["agent", "recipient"]:
                    add((key, v["item"], v["site"]), key, v)
        elif v := RULE.fullmatch(text):
            add(("rule", v["site"], v["group"], v["day"]), "state", v)
        else:
            return None
        recognized = m.end()
    if record[recognized:].strip():
        return None
    return facts


def resolve(facts, key):
    if facts is None:
        return None
    options = [x for x in facts if x.key == key]
    if not options and key[0] == "rule":
        options = [x for x in facts if x.key == (*key[:3], "Usually")]
    if len({x.value for x in options}) != 1:
        return None
    return options[0]


def interpret(text):
    if match := re.fullmatch(
        r"Who (?P<action>got|gave) the (?P<obj>[a-z]+) at the (?P<site>[a-z]+)\?", text
    ):
        return ("recipient" if match["action"] == "got" else "agent", match["obj"], match["site"])
    if match := re.fullmatch(
        r"On (?P<day>Monday|Tuesday|Wednesday|Thursday|Friday), is the (?P<site>[a-z]+) open or closed to (?P<kind>[a-z]+)\?",
        text,
    ):
        return ("rule", match["site"], match["kind"], "On " + match["day"])
    return None


def read(facts, request):
    k = interpret(request)
    return resolve(facts, k) if k is not None else None
