"""Independent model requests. The price and text of every option are fixed in advance."""

from hashlib import sha256

from .turn_brief import SHORT
from .turns import formatted

INTACT = ("short", "middle", "long")
PRIMARY = (*INTACT, "field", "linear", "lean")
SECONDARY = ("match", "first", "optimal", "rank")
ALL = (*PRIMARY, *SECONDARY)
CAP = {k: 256 for k in ALL} | {"middle": 512, "long": 1536, "lean": 1536}
WAVES = 16
PREFERENCE = ("field", "linear", "lean", "short", "middle", "long")


def build(name, question, body):
    if not name.strip() or not question.strip():
        raise ValueError("Check book and question")
    user = SHORT + body + f"Question. Book is {name}. {question}".rstrip()
    sealed = formatted(user)
    return user, sha256(sealed.encode()).hexdigest()


def tag(stage, arm, wave):
    if stage not in ("pilot", "test") or arm not in ("base", "extra"):
        raise ValueError("Check stage and comparison")
    if type(wave) is not int or not 1 <= wave <= (1 if stage == "pilot" else WAVES):
        raise ValueError("Invalid group of independent prompts")
    return f"finish-{stage}-{arm}-{wave:02d}"


def assignments(messages):
    """Issue all primary arms. Reuse bytes only for a supplementary counterfactual."""
    if set(messages) != set(ALL) or any(not isinstance(s, str) or not s for s in messages.values()):
        raise ValueError("Missing or repeated method")
    owner = {}
    observed = {}
    for k in (*PREFERENCE, *SECONDARY):
        text = messages[k]
        other = observed.setdefault(text, k)
        owner[k] = k if k in PRIMARY else other
    return owner


def work(item, options, tickets, order):
    """No prefix or generated token can pass from one request to the next."""
    if type(item) is not int or not order or len(order) != len(set(order)):
        raise ValueError("Check item and alternatives")
    turns = []
    for k in order:
        if (
            k not in ALL
            or not options[k]
            or type(tickets[k]) is not int
            or not 0 < tickets[k] <= 16384
        ):
            raise ValueError("Check role and encoded length")
        turns.append(dict(role=k, users=[options[k]], lengths=[[tickets[k], 0]]))
    return dict(item=item, turns=turns)


def validate(req, obs):
    if (
        req["item"] != obs["item"]
        or not len(req["turns"])
        or len(req["turns"]) != len(obs["results"])
        or obs["seconds"] < sum(x["seconds"] for x in obs["results"]) - 1e-5
    ):
        raise ValueError("Unexpected or incomplete response")
    for slot, (s, r) in enumerate(zip(req["turns"], obs["results"], strict=True)):
        if (
            slot != r["slot"]
            or s["role"] != r["role"]
            or r["level"] != 0
            or len(s["users"]) != 1
            or s["lengths"] != [[r["tokens"], 0]]
            or r["prefill"] != r["tokens"]
            or not 0 < r["tokens"] <= 16384
            or any(r[k] != 0 for k in ("kept", "offset", "dropped"))
            or not 0 < r["generated"] <= 80
            or not isinstance(r["text"], str)
            or not 0 <= r["prepare"] <= r["first"] <= r["seconds"]
        ):
            raise ValueError("Wrong order, number of tokens or timing")
