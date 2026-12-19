"""The fixed study arms, including the identifiers used by the measured service."""

import json
from dataclasses import dataclass

from src.data import OUT


@dataclass(frozen=True)
class Arm:
    route: str
    policy: str
    threshold: float = 0.0
    margin: float = 1.0
    mode: str = "combo"
    history: bool = True

    def request(self):
        return vars(self)


def arms(release):
    prices = json.loads((OUT / "twowiki.json").read_text())[release]
    config = {
        "learned": Arm("learned", "full"),
        "prior": Arm("direct", "full"),
        "graph": Arm("literal", "full"),
        "initial": Arm("learned", "full", mode="base"),
        "best": Arm("learned", "full", margin=1e5),
        "plain": Arm("learned", "full", mode="plain", history=False),
        "linear": Arm("learned", "none", history=False),
        "lookup": Arm("learned", "full", mode="lookup"),
        "vocab": Arm("learned", "full", mode="vocab", history=False),
        "fast": Arm("learned", "none"),
        "full": Arm("quick", "full"),
        "none": Arm("quick", "none"),
        "long": Arm("quick", "long"),
        "unresolved": Arm("quick", "unresolved"),
        "quick_plain": Arm("quick", "long", mode="plain", history=False),
        "quick_linear": Arm("quick", "none", history=False),
    }
    for key in ["primary", "low"]:
        for name, value in prices[key].items():
            config[name + ("_low" if key == "low" else "")] = Arm("quick", name, value)
    return config


TIMED = (
    "learned",
    "prior",
    "plain",
    "linear",
    "full",
    "none",
    "long",
    "unresolved",
    "quick_plain",
    "quick_linear",
    "joint",
    "joint_low",
    "risk",
    "risk_low",
    "gain",
    "gain_low",
    "margin",
    "margin_low",
    "whole",
    "all_low",
    "whole_low",
    "all_low_low",
)
