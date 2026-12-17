"""Build the common price policy from observable requests and fitted weights."""

from src.beacon import require
from src.dividend import QUOTES, Context
from src.dividend_model import HOME, Forecast
from src.dividend_policy import Opening
from src.velocity_store import check_seals

from .nearby_data import file_digest
from .reader_replay import records
from .rescue_estimate import initial, prepare
from .scout_select import features


def models():
    check_seals("DIVIDEND-FIT", "DIVIDEND-FIT-CODE")
    require(
        {r["inventory"] for r in records("dividend_fit")} == {file_digest(HOME / "models.json")},
        "Unverified regressions",
    )
    return {k: Forecast(k) for k in QUOTES}


def setup(panel, words, y, law, forecasts):
    maps = features(panel, y)
    pair = initial(y, words, maps)
    x = prepare(pair, 0.75, 1.0)
    context = Context.make(y, words.features(y, "bag"), maps)
    return Opening(x, law, context, forecasts)
