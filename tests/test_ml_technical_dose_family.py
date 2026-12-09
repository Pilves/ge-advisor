import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
expit = pytest.importorskip("scipy.special").expit

from ge_advisor.reference_data import FamilyItem, ItemFamily  # noqa: E402
from ml import technical_dose_family as dose  # noqa: E402
from ml.hourly_regime import HOUR  # noqa: E402


def fixtures():
    ids = np.arange(101, 106)
    items = tuple(FamilyItem(i, "", "", j + 1) for j, i in enumerate(ids[:4]))
    families = (ItemFamily("A", "dose", items, (), True),)
    # The three peers' previous per-dose levels are 10, 20, 30; latest 11, 22, 24.
    unit = np.array([[10, 10, 20, 30, 1000]] * 3 + [[13, 11, 22, 24, 1000]] * 5, dtype=float)
    prices = unit * np.array([1, 2, 3, 4, 1])
    volumes = np.ones_like(prices)
    tape = (ids, prices.copy(), volumes.copy(), prices.copy(), volumes.copy(), np.ones(8, bool))
    rows = pd.DataFrame({"ts": 5 * HOUR, "item_id": ids}, index=[1, 3, 6, 7, 8])
    return families, tape, rows


def test_reviewed_membership_and_exact_cutoff():
    assert dose.dated_families(dose.MAPPING_AVAILABLE) == ()
    fam = dose.dated_families(dose.MAPPING_AVAILABLE + 1)
    assert len(fam) == 19
    assert len({v.item_id for f in fam for v in f.items}) == 76
    assert all(sorted(v.doses for v in f.items) == [1, 2, 3, 4] for f in fam)


def test_scalar_parity_and_peer_return_without_focal():
    families, tape, rows = fixtures()
    result = dose.features(rows, tape, 0, families)
    assert result.dose_supported.tolist() == [True] * 4 + [False]
    assert result.dose_mapped.equals(result.dose_supported)
    assert result.loc[1, "dose_parity"] == pytest.approx(np.tanh(10 * np.log(13 / 22)))
    assert result.loc[1, "peer_momentum"] == pytest.approx(np.tanh(10 * np.log(1.1)))
    for array in [tape[1], tape[3]]:
        array[:, 0] *= 20
        array[:, -1] *= 34
    changed = dose.features(rows, tape, 0, families)
    assert changed.loc[1, "dose_parity"] > result.loc[1, "dose_parity"]
    assert changed.loc[1, "peer_momentum"] == result.loc[1, "peer_momentum"]


def test_four_contiguous_funded_bars_require_two_consistent_peers():
    families, tape, rows = fixtures()
    tape[2][1, 1] = 0
    result = dose.features(rows, tape, 0, families)
    assert result.loc[1, "dose_supported"]
    assert result.loc[1, "peer_momentum"] == pytest.approx(
        np.tanh(10 * (np.log(1.1) + np.log(0.8)) / 2)
    )
    tape[4][2, 2] = 0
    result = dose.features(rows, tape, 0, families)
    assert result.loc[1, "dose_mapped"] and not result.loc[1, "dose_supported"]
    np.testing.assert_array_equal(result.loc[1, dose.FEATURES].to_numpy(dtype=float), [0.0, 0.0])
    tape[3][3, 3] = np.nan
    assert not dose.features(rows, tape, 0, families).loc[7, "dose_supported"]


def test_later_and_unrelated_prices_never_enter_either_predictor():
    families, tape, rows = fixtures()
    before = dose.features(rows, tape, 0, families)
    for matrix in tape[1:5]:
        matrix[4:, :] = 99999
        matrix[:, -1] = 0
    pd.testing.assert_frame_equal(before, dose.features(rows, tape, 0, families))
    disabled = dose.features(rows, tape, 0, ())
    assert not disabled.dose_mapped.any()
    assert not disabled.dose_supported.any()
    assert (disabled[dose.FEATURES] == 0).all().all()


def test_offset_regression_satisfies_registered_score_equation():
    x = np.array([[-0.3, 0.4], [0.2, -0.7], [0.5, 0.6], [-0.1, 0.7]])
    off = np.array([-1.4, -0.2, -0.8, -1.0])
    y = np.array([0, 1, 1, 0])
    b = dose.fit_adjustment(off, x, y)
    np.testing.assert_allclose(x.T @ (expit(off + x @ b) - y) + 4 * b, [0, 0], atol=1e-6)
    np.testing.assert_array_equal(dose.fit_adjustment([], [], []), [0, 0])
