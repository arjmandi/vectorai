from interpreter import Response, answer
from stories import parse


def test_binding_swap():
    q = "Who received the milk?"
    a = parse("Mary handed the milk to Fred.")
    b = parse("Fred handed the milk to Mary.")
    assert answer([a, b], q, 1) == Response("Fred", (0,))
    assert answer([b, a], q, 1) == Response("Mary", (0,))
    assert answer([a, b], "Who gave the milk to Mary?", 2).answer == "Fred"
    assert answer([a, b], "What did Mary give to Fred?", 2).answer == "milk"


def test_negative_clause():
    yes = parse("Sandra is in the bedroom.")
    no = parse("Sandra is no longer in the bedroom.")
    assert answer([yes, no], "Is Sandra in the bedroom?", 1) == Response("yes", (0,))
    assert answer([yes, no], "Is Sandra in the bedroom?", 2) == Response("no", (1,))
    assert answer([yes, no], "Is Sandra in the office?", 2) == Response()


def test_composition():
    facts = list(
        map(
            parse,
            [
                "Sandra went to the bathroom.",
                "Mary went to the office.",
                "Sandra took the apple there.",
                "Sandra moved to the kitchen.",
                "Sandra dropped the apple.",
                "Sandra went to the garden.",
            ],
        )
    )
    q = "Where is the apple?"
    assert answer(facts, q, 2) == Response()
    assert answer(facts, q, 3) == Response("bathroom", (2, 0))
    assert answer(facts, q, 4) == Response("kitchen", (2, 3))
    assert answer(facts, q, 6) == Response("kitchen", (4, 3))
    facts[2] = parse("Mary took the apple there.")
    assert answer(facts, q, 4) == Response("office", (2, 1))
