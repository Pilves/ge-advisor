"""One-hour offline scoring, including a later date than the original experimental tape."""

import csv
import io
import json
import sqlite3
import sys
from contextlib import closing

import pytest

pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ge_advisor import db  # noqa: E402
from ge_advisor.config import Config  # noqa: E402
from ml import hourly_regime as h  # noqa: E402
from ml import technical_forecast as live  # noqa: E402

# Synthetic Sunday after the original experiment's last fold.
ISSUE = h.FOLDS[-1] + 9 * h.DAY + 10 * h.HOUR


@pytest.fixture
def market(tmp_path, monkeypatch):
    path = tmp_path / "hourly.db"
    db.initialize_storage(Config(db_path=path))
    with closing(sqlite3.connect(path)) as c:
        for step in range(105):
            t = ISSUE - (106 - step) * h.HOUR
            rows = []
            for item in range(30):
                reference = 220 + item
                price = reference - 18 if (step + item) % 17 == 0 else reference
                rows.append((item + 1, price + 5, 100 + step % 5, price, 100 + item))
            db.upsert_buckets(c, "1h", t, rows, fetched_at=t + h.HOUR + 60)
    monkeypatch.setattr(live.time, "time", lambda: ISSUE + 8 * h.HOUR)
    return path


def test_checkpoint_ending_at_last_feature_can_score_and_future_prices_do_not_change_it(market):
    info, scores = live.score_hour(market, ISSUE)
    assert info["feature_last_hour"] == ISSUE - 2 * h.HOUR
    assert info["latest_feature_receipt"] < ISSUE
    assert (info["target_first_hour"], info["target_last_hour"]) == (
        ISSUE + h.HOUR,
        ISSUE + 2 * h.HOUR,
    )
    assert info["feature_first_hour"] == ISSUE - 13 * h.HOUR
    assert info["input_receipts_before"] == ISSUE < info["generated_at"]
    assert info["training_receipts_before"] == ISSUE // h.DAY * h.DAY - 4 * h.HOUR
    assert 0 < info["training_drops"] < info["training_complete"]
    assert (scores.ts == ISSUE).all()
    assert not {"label", "hit_lower", "hit_upper"} & set(scores.columns)
    for arm in live.model.POLICIES:
        assert scores[arm].between(0, 1).all()
        assert scores[arm + "_watch"].sum() == 1

    with closing(sqlite3.connect(market)) as c:
        for offset in range(-1, 4):
            t = ISSUE + offset * h.HOUR
            db.upsert_buckets(c, "1h", t, [(700, 999_999, 1, 1, 1)], fetched_at=t + h.HOUR + 60)
    second_info, second = live.score_hour(market, ISSUE)
    pd.testing.assert_frame_equal(scores, second, check_exact=True)
    assert second_info["market_sha256"] != info["market_sha256"]


def test_forecast_rejects_unavailable_inputs_and_accepts_an_early_asof(market):
    # An earlier as-of can legitimately issue after the reference bar's nominal delay.
    as_of = ISSUE - 33 * 60
    _, early = live.score_hour(market, ISSUE, as_of=as_of)
    assert len(early)
    with closing(sqlite3.connect(market)) as c, c:
        c.execute("UPDATE fetch_log SET fetched_at=? WHERE ts=?", (as_of, ISSUE - 2 * h.HOUR))
    with pytest.raises(ValueError, match="as-of feature window"):
        live.score_hour(market, ISSUE, as_of=as_of)
    with pytest.raises(ValueError, match="lacks the latest"):
        live.score_hour(market, ISSUE + h.HOUR)
    with pytest.raises(ValueError, match="publication allowance"):
        live.score_hour(market, ISSUE, as_of=ISSUE - h.HOUR)
    with pytest.raises(ValueError, match="no later"):
        live.score_hour(market, ISSUE, as_of=ISSUE + 11 * h.HOUR)


@pytest.mark.parametrize("bad", [True, h.EPOCH, ISSUE + 1, float(ISSUE), "2026-11-20", 2**64])
def test_invalid_issue_fails_before_opening_a_checkpoint(tmp_path, bad):
    with pytest.raises(ValueError, match="whole post-epoch UTC hour"):
        live.score_hour(tmp_path / "missing.db", bad)


def test_csv_and_json_preserve_cutoff_and_watch_fields(market, monkeypatch, capsys):
    # Isolate format checks from the expensive fold calculation.
    info, rows = live.score_hour(market, ISSUE)
    monkeypatch.setattr(live, "score_hour", lambda path, issue, **settings: (info, rows))
    monkeypatch.setattr(sys, "argv", ["technical_forecast", str(market), str(ISSUE)])
    live.main()
    result = json.loads(capsys.readouterr().out)
    assert result["market_sha256"] == info["market_sha256"]
    assert result["rows"] == rows.to_dict("records")
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--format", "csv"])
    live.main()
    first = next(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert int(first["input_receipts_before"]) == ISSUE
    assert first["combined_watch"] in ("True", "False")


def test_sealed_forecast_has_all_arms_and_terms_and_cannot_be_replaced(
    market, tmp_path, monkeypatch
):
    path = tmp_path / "sealed.json"
    monkeypatch.setattr(live.time, "time", lambda: ISSUE - 90)
    result = live.seal_paper_hour(market, ISSUE, path)
    assert result["issued_at"] < result["issue"]
    assert result["orders"]
    for name in (*live.model.POLICIES, "identity", "identity_ta"):
        assert sum(r[name + "_watch"] for r in result["orders"]) == 1
    assert all({"bid", "ask", "qty", "reference_gp"} <= set(r) for r in result["orders"])
    prior = path.read_bytes()
    with pytest.raises(FileExistsError):
        live.seal_paper_hour(market, ISSUE, path)
    assert path.read_bytes() == prior
    monkeypatch.setattr(live.time, "time", lambda: ISSUE)
    with pytest.raises(ValueError, match="hour has begun"):
        live.seal_paper_hour(market, ISSUE, tmp_path / "late.json")
    assert not (tmp_path / "late.json").exists()
