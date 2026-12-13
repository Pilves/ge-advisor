"""Small deterministic tests for the paired-price experiment. No account data."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ge_advisor.engine.tax import break_even_ask, unit_profit  # noqa: E402
from ml.ask_choice import fit, registry, replay, response  # noqa: E402
from ml.roundtrip import advise, grade, outcomes, selection  # noqa: E402
from ml.roundtrip.market import BAR, DAY, STEP, Grid, midnight  # noqa: E402
from ml.roundtrip.wallet import EXEMPT, Wallet  # noqa: E402

TS = midnight("2026-12-03") + 30
ITEM = 4151


@pytest.fixture
def book():
    grid = Grid.__new__(Grid)
    grid.start = TS - 30 - DAY
    grid.step = STEP
    grid.seen = np.arange(grid.start + STEP + 15, grid.start + 2 * DAY, STEP)
    grid.bars = np.zeros((len(grid.seen), 2), dtype=BAR)
    return SimpleNamespace(five=grid, index={ITEM: 0, ITEM + 1: 1}, meta={"reconstruct_before": 0})


def entry():
    return pd.DataFrame(
        [
            dict(
                ts=TS,
                item_id=ITEM,
                family=ITEM,
                buy_limit=20,
                qty=10,
                bid=100,
                ask=110,
                unit_profit=8,
                cost=1000,
                held=0.4,
                sold=0.6,
                markdown=0.02,
                hours=1.0,
                gp=40.0,
                rate=40.0,
            )
        ]
    )


def fractions(units=0.0, loss=0.0, time=0.0):
    return {k: np.array([v]) for k, v in zip(response.FRACTIONS, (units, loss, time), strict=True)}


def test_smallest_profitable_ask_including_tax_plateaus_and_cap():
    check = [
        (i, p, b)
        for i in [ITEM, next(iter(EXEMPT))]
        for b in (1, 98, 248_000_000, 250_000_000, 9_000_000_000)
        for p in (1, 2, 3, 7, 49, 50, 51, 100)
    ]
    frame = pd.DataFrame(
        [
            dict(item_id=i, bid=b, ask=break_even_ask(b + p, i in EXEMPT), unit_profit=p)
            for i, p, b in check
        ]
    )
    cheaper, margins = response.alternative(frame)
    for (i, p, b), c, m in zip(check, cheaper, margins, strict=True):
        assert unit_profit(b, int(c), i in EXEMPT) == m == (p + 1) // 2
        assert int(c) == break_even_ask(b + int(m), i in EXEMPT)
    f = entry().assign(ask=150, bid=146, unit_profit=1)
    assert response.alternative(f)[0].item() == 150
    with pytest.raises(ValueError, match="margin"):
        response.alternative(f.assign(unit_profit=2))


def test_evidence_separates_new_buyer_volume_and_excludes_late_prices(book):
    g = book.five
    j = g.index(TS)
    g.seen[j - 1] = TS
    g.bars[j - 1, 0] = (98, 1000, 107, 3000)
    g.bars[j, 0] = (98, 4000, 200, 6000)
    g.bars[j - 2, 0] = (98, 9, 106, 5)
    g.bars[j - 3, 0] = (98, 11, 110, 15)
    x = response.design(book, entry())
    assert tuple(x) == response.FIELDS
    assert x.extra_3.item() == pytest.approx(np.log1p(5 / 10))
    assert x.original_3.item() == pytest.approx(np.log1p(15 / 10))
    assert x.frequency_3.item() == 1 and x.seen.item() == 71
    g.bars[j - 1 : j + 1, 0] = (70, 10000, 240, 10000)
    pd.testing.assert_frame_equal(x, response.design(book, entry()))


def test_same_bid_fills_before_cheaper_ask_earns_extra_sales(book):
    f = entry()
    g = book.five
    j = g.index(TS)
    g.bars[j + 1, 0] = (100, 100, 111, 100)
    g.bars[j + 2, 0] = (100, 100, 120, 100)
    g.bars[j + 3, 0] = (98, 100, 106, 100)
    qty = f.qty.to_numpy()
    a = outcomes.label(book, f, qty, TS + DAY)
    b = outcomes.label(book, f.assign(ask=106), qty, TS + DAY)
    assert a.sold.item() == 0 and a.held.item() == 1 and b.sold.item() == 1
    gain = fit.targets(a, b).iloc[0]
    assert gain.units == gain.units_base == 1
    assert gain.loss == gain.loss_base > 0 and gain.time == gain.time_base > 0
    with pytest.raises(ValueError, match="purchases"):
        fit.targets(a, b.assign(arrive=0.0))
    with pytest.raises(ValueError, match="delay"):
        fit.targets(b, a)


def test_same_stack_pays_the_lower_margin_on_every_unit():
    f = entry()
    # Six sales give up four GP each. Zero extra recovery pays no offset.
    poor = response.evaluate(f, fractions()).iloc[0]
    assert poor.lower_gp == pytest.approx(16)
    assert poor.chosen_ask == 110 and poor.joint == 40
    good = response.evaluate(f, fractions(1.0, 1.0, 0.75)).iloc[0]
    assert good.lower_gp == pytest.approx(40)
    assert good.lower_hours == pytest.approx(0.5)
    assert good.chosen_ask == 106 and good.joint == pytest.approx(80)
    tie = response.evaluate(f, fractions(1.0, 1.0, 0.0)).iloc[0]
    assert tie.chosen_ask == 110
    with pytest.raises(ValueError, match="response"):
        response.evaluate(f, fractions(1.01))


def test_time_saved_respects_minimum_holding_time_and_one_gp_edges():
    r = response.evaluate(entry(), fractions(0.0, 0.0, 1.0)).iloc[0]
    assert r.lower_hours == pytest.approx(1.0)
    no_room = entry().assign(ask=103, unit_profit=1)
    r = response.evaluate(no_room, fractions(1.0, 1.0, 1.0)).iloc[0]
    assert r.lower == r.chosen_ask == 103 and r.joint == 40


def test_price_policy_preserves_original_ranking_until_joint_choice():
    a = entry()
    b = a.assign(item_id=ITEM + 1, family=ITEM + 1, gp=60.0, rate=60.0)
    table = pd.concat([a, b], ignore_index=True).assign(
        lower=106, chosen_ask=[106, 110], joint=[80.0, 60.0]
    )
    for key in replay.POLICIES:
        wallet = Wallet(1500, 1, 10)
        chosen = replay.choose(table, wallet, key)
        assert len(chosen) == 1
        assert chosen[0].item_id == (ITEM if key == "joint" else ITEM + 1)
        assert chosen[0].ask == (106 if key in ("always", "joint") else 110)
        wallet.place(TS, chosen)
        assert wallet.cash == 500
        assert not replay.choose(table, wallet, key)


def test_same_board_and_fixed_wallet_match_exactly(book):
    g = book.five
    j = g.index(TS)
    g.bars[j + 1, 0] = (100, 100, 102, 100)
    g.bars[j + 3, 0] = (98, 100, 106, 100)
    f = entry()
    table = pd.concat([f, response.evaluate(f, fractions(1.0, 1.0, 0.75))], axis=1)
    fixed = replay.fixed_board(book, table, 10000)["results"]
    assert fixed["original"]["basis"] == 1000
    assert fixed["exit"]["basis"] == 0 and fixed["exit"]["gp"] == 40
    assert fixed["exit"]["bought_gp"] == fixed["original"]["bought_gp"]
    books = replay.wallets(10000, [10])
    standard = {("10", "rate"): Wallet(10000, 8, 10)}
    start = TS - 30
    end = start + grade.SESSION
    replay.run(books, book, {TS: table}, start, end, end)
    grade._run(standard, book, {}, {TS: table}, start, end, end, {})
    a = grade.single_session(books["10", "original"], book, start, end)
    b = grade.single_session(standard["10", "rate"], book, start, end)
    assert {k: a[k] for k in b} == b
    assert a["cheaper"] == 0 and a["eligible"] == 1


def test_pinned_weights_and_earliest_prediction(book, tmp_path, monkeypatch):
    ref, _ = advise.load(passive=True)
    paired = registry.load()
    assert ref["fit"]["tickets"] == paired["fit"]["tickets"] == 936536
    assert paired["fit"]["eligible"] == 882324
    actual = response.extend(paired, book, entry())
    assert actual.chosen_ask.item() in [110, 106]
    assert actual.joint.item() >= actual.rate.item()
    earlier = entry().assign(ts=paired["fit"]["cutoff"] - 1)
    with pytest.raises(ValueError, match="before"):
        response.extend(paired, book, pd.concat([entry(), earlier.assign(ask=103, unit_profit=1)]))
    fake = tmp_path / "wrong.json"
    fake.write_text("{}")
    monkeypatch.setattr(registry, "PATH", fake)
    with pytest.raises(ValueError, match="Unexpected"):
        registry.load()


def test_action_group_rejects_repeated_or_mispriced_terms(book):
    paired = registry.load()
    a = entry()
    for bad in (pd.concat([a, a]), a.assign(rate=17.0), a.assign(qty=30), a.assign(cost=123)):
        with pytest.raises(ValueError, match="passive offers"):
            replay.group(book, paired, bad)
    assert selection.family(ITEM) == ITEM
