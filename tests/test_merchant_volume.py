from types import SimpleNamespace as Record

import pytest

from ml import merchant_volume as volume


def test_reduced_volume_is_local_and_preserves_shape_and_decay():
    table = {"bands": [1000, None], "tails": [0.5, 2], "scales": [[0.4, 0.3], [0.2, 0.1]]}

    def factory(cap, slots, mode):
        assert (cap, slots, mode) == (100_000_000, 8, "g0b")
        return Record(account=Record(buy_scale=table, sell_scale=table))

    for setting, (buy, sell) in volume.SHARES.items():
        if setting == "through":
            continue
        account = volume.account(factory, setting).account
        for adjusted, factor in [(account.buy_scale, buy), (account.sell_scale, sell)]:
            assert adjusted["tails"] == table["tails"] and adjusted["bands"] == table["bands"]
            assert adjusted["scales"] == [
                [n * factor for n in values] for values in table["scales"]
            ]
            assert adjusted is table if factor == 1 else adjusted is not table
    assert table["scales"] == [[0.4, 0.3], [0.2, 0.1]]
    for value in (0, -1, 1.01):
        with pytest.raises(ValueError):
            volume.attenuate(table, value)
    with pytest.raises(ValueError):
        volume.account(factory, "unexpected")


@pytest.mark.parametrize("buy,near,through", [(True, 102, 98), (False, 98, 102)])
def test_crossing_requires_a_whole_interval_and_strictly_better_terms(buy, near, through):
    good = Record(price=through, volume=1)
    assert volume.eligible(good, 100, buy, 300, 300)
    assert not volume.eligible(good, 100, buy, 301, 300)
    assert not volume.eligible(good, 100, buy, None, 300)
    assert not volume.eligible(None, 100, buy, 1, 300)
    for price in (100, near):
        assert not volume.eligible(Record(price=price, volume=100), 100, buy, 1, 300)
    assert not volume.eligible(Record(price=through, volume=0), 100, buy, 1, 300)


def test_manager_sees_every_clock_and_relisting_resets_eligibility():
    settled = []

    def factory(*args):
        return Record(account=Record(_bar=lambda ticket, bar, start: settled.append((bar, start))))

    through = volume.account(factory, "through").account
    calibrated = volume.account(factory, "fitted").account
    ticket = Record(buy_done=False, buy_price=10, buy_at=30)
    bar = Record(low=Record(price=9, volume=5), high=Record(price=15, volume=6))
    through._bar(ticket, bar, 0)
    through._bar(ticket, bar, 300)
    ticket.buy_price, ticket.buy_at = 11, 601
    through._bar(ticket, bar, 600)
    ticket.buy_done, ticket.price, ticket.list_at = True, 14, 1000
    through._bar(ticket, bar, 900)
    through._bar(ticket, bar, 1200)
    ticket.price, ticket.list_at = 15, 1300
    through._bar(ticket, bar, 1500)
    calibrated._bar(ticket, bar, 1500)
    assert settled == [
        (None, 0),
        (bar, 300),
        (None, 600),
        (None, 900),
        (bar, 1200),
        (None, 1500),
        (bar, 1500),
    ]


def test_choose_worst_paired_daily_median_without_later_inputs():
    tiers = {
        k: {
            "native": [0, 1, 2, 3, 4, 5],
            "stable": [3, 4, 5, 6, 7, 8],
            "risky": [6, 7, 8, 9, 10, 11],
        }
        for k in volume.SHARES
    }
    tiers["sell_quarter"]["risky"] = [-9, -9, -9, 3, 100000, 100000]
    winner, stats = volume.earlier_pick(tiers)
    assert winner == "stable" and stats["stable"]["worst"] == 3
    assert stats["risky"]["worst"] == -4.5
    for table in tiers.values():
        table["a"] = table["stable"].copy()
    assert volume.earlier_pick(tiers)[0] == "a"
    tiers["fitted"]["stable"][-1] += 1
    assert volume.earlier_pick(tiers)[0] == "stable"
    tiers["fitted"]["stable"].append(1)
    with pytest.raises(ValueError, match="six complete"):
        volume.earlier_pick(tiers)
    with pytest.raises(ValueError, match="settings"):
        volume.earlier_pick({"fitted": tiers["fitted"]})
    tiers["quarter"].pop("native")
    with pytest.raises(ValueError, match="native"):
        volume.earlier_pick(tiers)
