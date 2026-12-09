import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import native_menu_learning as study  # noqa: E402


def quote(i):
    return dict(
        rank=i,
        item_id=i,
        bid=50,
        qty=300,
        unit_profit=2,
        rank_ep=12,
        e_buy_rank=50,
        e_sell_rank=200,
        touch_rate_buy=50,
        touch_rate_sell=60,
        margin_fraction=0.04,
        vol_ratio=1.3,
    )


def test_selection_respects_search_width_ties_and_native_fallback():
    menu = [quote(i) for i in range(1, 8)]

    class Regressor:
        def __init__(self, seq):
            self.seq = np.asarray(seq)

        def predict(self, design):
            assert len(design) == 7
            return self.seq

    top, wide = study.select(Regressor([1, 5, 5, 1, 0, 2, 10]), menu)
    assert (top["rank"], wide["rank"]) == (2, 7)
    assert study.select(Regressor([-4, -1, -3, -2, -1, 0, -1]), menu) == (menu[0], menu[0])
    assert study.select(None, menu) == (menu[0], menu[0])
    with pytest.raises(ValueError, match="contiguous"):
        study.select(None, [menu[3]])


def test_tree_weights_earlier_menus_equally_and_uses_only_mature_receipts():
    hour = study.replay.HOUR
    day = study.replay.FORWARD_START
    cutoff = day - 2 * hour
    stamps = [day - (i + 5) * hour for i in range(14)]
    menus = {ts: [quote(j + 1) for j in range(10 if i % 2 else 100)] for i, ts in enumerate(stamps)}
    menus[day - 4 * hour] = [quote(1)]

    class Tape:
        def known(self, before):
            assert before == cutoff
            return "before"

        def outcomes(self, ts, menu, scenario, known, before):
            assert ts + 2 * hour < cutoff and known == "before"
            result = []
            for o in menu:
                positive = len(menu) == 10
                result.append(
                    dict(
                        o,
                        occupied_minutes=30 if positive else 90,
                        realized_matched_gp=100 if positive else -20,
                        uncertain_active_buckets=0,
                        label_available_at=cutoff if ts in stamps[-2:] else cutoff - 10,
                    )
                )
            return result, "scored"

    reg, audit = study.fit(Tape(), menus, day)
    assert (audit["tickets"], audit["menus"]) == (660, 12)
    assert audit["latest_label_receipt"] < cutoff
    value = reg.predict([study.design(quote(1))])[0]
    assert value == pytest.approx(60 * (100 - 20) / (30 + 90))


def test_funded_rate_bridge_separates_shared_and_exclusive_issue_clocks():
    # Engine = 60 GP / 60 min, model = 40 GP / 80 min, a −30 GP/h difference.
    def order(t, gp, minutes):
        return dict(ts=t, realized_matched_gp=gp, occupied_minutes=minutes)

    arm = study.PRIMARY
    rows = [
        {"engine": order(1, 20, 20), arm: order(1, 30, 30)},
        {"engine": order(2, 40, 40), arm: order(2, 99, 90)},
        {"engine": order(3, 99, 90), arm: order(3, 10, 50)},
    ]
    summary = {
        "engine": {"one_account": dict(gain_at_cost_gp=60, occupied_minutes=60)},
        arm: {"one_account": dict(gain_at_cost_gp=40, occupied_minutes=80)},
    }
    actions = {
        "engine": {1: "accepted", 2: "accepted", 3: "busy"},
        arm: {1: "accepted", 2: "cash", 3: "accepted"},
    }
    result = study.funded_difference(rows, summary, actions)
    assert result["both"]["contribution_gp_per_hour"] == 0
    assert result["engine_only"]["other_account_skipped_cash"] == 1
    assert result["learned_only"]["other_account_skipped_busy"] == 1
    assert sum(r["contribution_gp_per_hour"] for r in result.values()) == -30
