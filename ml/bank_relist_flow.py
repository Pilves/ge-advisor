"""Price-qualified buyer volume as a simple relisting benchmark."""

from ge_advisor.engine.tax import net_proceeds
from ml.bank_relist_model import lot_features


def predict_increment(ts, item_id, bid, ask, qty, records, receipts, exempt=False):
    """Value the last half-hour's executable volume at the current recovery per unit."""
    observation = lot_features(ts, item_id, bid, ask, qty, records, receipts, exempt)
    if observation is None:
        return None
    features, mark = observation
    gain_per_unit = max(0, net_proceeds(ask, exempt) - mark)
    return qty * features["recent_fill_fraction"] * gain_per_unit
