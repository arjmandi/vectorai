"""Only public calibration and pretrained model assets for the new experiments."""

from relation_fit import loaded as attention
from relation_law import model
from relation_order_fit import loaded as order
from relation_static import join
from relation_static_fit import loaded as extra
from turn_write import shared as previous


def shared():
    m, tok, p, d, static, nets = previous()
    p.update(order())
    static, nets = join(static, nets, extra())
    public = model(d, attention())
    return m, tok, p, d, static, nets, public
