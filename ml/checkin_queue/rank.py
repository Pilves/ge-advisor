"""Use one funded board for both plausible levels of competition."""

import numpy as np

from ml.checkin_queue import features as f
from ml.checkin_queue.train import SCHEMA
from ml.checkin_study.wallet import Bid
from ml.exported_trees import raw_score

CONTROL = "live"
PRIMARY = "both"
ALTERNATIVES = (PRIMARY, "history", "model", "ordinary")
POLICIES = (CONTROL, *ALTERNATIVES)


def validate(model, at):
    if (
        model["schema"] != SCHEMA
        or model["features"] != list(f.FEATURES)
        or set(model["heads"]) != set(f.HEADS)
        or not 0 < model["fit"]["last_target"] < model["fit"]["cutoff"] <= at
    ):
        raise ValueError("Invalid training horizon or estimator")


def compare(x, pred, cost, edge):
    """Keep predictions for return, downside and stock on their original scales."""
    if (
        x.shape != (len(cost), len(f.FEATURES))
        or pred.shape != (len(cost), len(f.HEADS))
        or edge.shape != cost.shape
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Incomplete forecasts")
    buy, sell = x[:, 0], x[:, 1]
    rules = []
    learned = []
    for j in (0, 1):
        begin = len(f.BASE) + j * len(f.STATS)
        held = x[:, begin + f.STATS.index("held")]
        mean = x[:, begin + f.STATS.index("mean")]
        error = x[:, begin + f.STATS.index("stderr")]
        rules.append(cost * (mean - error) / (buy + sell * (1 + held)))
        pos, neg, left = pred[:, j * 3 : j * 3 + 3].T
        gain = np.clip(pos, 0, 1.5) * edge
        loss = np.clip(neg, 0, 1) * cost
        learned.append((gain - loss) / (buy + sell * (1 + np.clip(left, 0, 1))))
    history = np.minimum(*rules)
    model = np.minimum(*learned)
    return {
        PRIMARY: np.minimum(history, model),
        "history": history,
        "model": model,
        "ordinary": np.minimum(rules[0], learned[0]),
    }


def order(score, cost, ids, quantity, keys):
    eligible = keys[(score[keys] > 0) & np.isfinite(score[keys])]
    priority = np.lexsort((quantity[eligible], ids[eligible], cost[eligible], -score[eligible]))
    return eligible[priority]


class Boards:
    """Share forecasts only when both the exact quantity and the item match."""

    def __init__(self, menu, capital, model, t):
        validate(model, t)
        self.offers = menu.offers
        self.rows = {}
        self.ranks = {}
        pairs = {}
        index = []
        for balance in sorted(set(capital)):
            item, qty = menu.actions(balance)
            numbers = []
            for key in zip(item.tolist(), qty.tolist(), strict=True):
                if key not in pairs:
                    pairs[key] = len(index)
                    index.append(key)
                numbers.append(pairs[key])
            self.rows[balance] = np.asarray(numbers, dtype=np.int64)
        self.item, self.qty = np.asarray(index, dtype=np.int64).reshape(-1, 2).T
        self.ids = np.array([o.item_id for o in self.offers])[self.item]
        self.cost = menu.bid[self.item] * self.qty
        x = f.features(menu, self.item, self.qty)
        pred = np.column_stack([raw_score(model["heads"][name], x) for name in f.HEADS])
        self.score = compare(x, pred, self.cost, menu.edge[self.item] * self.qty)

    def ranking(self, balance, policy):
        if (balance, policy) not in self.ranks:
            self.ranks[balance, policy] = order(
                self.score[policy], self.cost, self.ids, self.qty, self.rows[balance]
            ).tolist()
        return self.ranks[balance, policy]

    def choose(self, account, balance, policy, cash, free, blocked):
        if not 0 <= free <= 8 or cash < 0 or cash > balance:
            raise ValueError("Invalid current balance")
        used = set(blocked)
        bids = []
        for k in self.ranking(balance, policy):
            if not cash or len(bids) == free:
                break
            o = self.offers[self.item[k]]
            if o.family in used or self.cost[k] > cash:
                continue
            qty = int(self.qty[k])
            if not 0 < qty * o.bid <= balance // 4:
                raise ValueError("Order exceeds individual budget")
            if qty > o.limit:
                account.cnt["extended"] += 1
            bids.append(Bid(o.item_id, o.family, o.bid, o.ask, qty, o.recipe))
            used.add(o.family)
            cash -= int(self.cost[k])
        return bids
