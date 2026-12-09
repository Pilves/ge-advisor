import csv
import hashlib
import json
from contextlib import closing

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")
from ge_advisor import db  # noqa: E402
from ml import hourly_regime_economics as econ  # noqa: E402
from ml.replay_session_engine import run as engine  # noqa: E402


@pytest.mark.parametrize(
    ("study", "all_policies", "expected_comparisons"),
    [
        ("regime", "all_five", {"pooled-post", "regime-post"}),
        ("ta", "all_six", {"trend-base", "flow-base", "combined-base"}),
        ("ta_identity", "all_four", {"identity_ta-identity"}),
    ],
)
def test_replay_reconstructs_only_known_inputs_and_grades_the_same_slots(
    tmp_path, study, all_policies, expected_comparisons
):
    market = tmp_path / "physical.db"
    ts = econ.FIRST_TEST + 86400
    early, later = ts - 3600, ts + 3600
    # Combined legacy-style backup, as used historically. Its blank personal tables stay blank.
    with closing(db.connect(market)) as c:
        db.migrate(c)
        db.upsert_items(c, [(2, "Cannonball", False, 100, None, None, 5)], ts - 1)
        for tick in range(early - 13 * 300, later + 21600, 300):
            db.upsert_buckets(c, "5m", tick, [(2, 2010.0, 40, 1940.0, 40)])
            db.record_fetch(c, "5m", tick, tick + 305, 200, 1200)
        # This latest snapshot must enter only the final clock, after its time of receipt.
        db.upsert_latest(c, [(2, 2000, ts, 1930, ts)], ts + 300)
    work = tmp_path / "engine"
    work.mkdir()
    baseline = engine([early, ts, later], market, [], work)
    assert baseline[0]["status"] == "no_dated_catalogue"
    assert baseline[1]["latest_rows"] == 0 and baseline[2]["latest_rows"] == 1

    clocks = tmp_path / "picks.csv"
    arms = (*econ.MODELS[study], "item", "engine")
    flags = [x + "_watch" for x in arms[:-1]]
    with clocks.open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=["ts", "item_id", "reference_gp", *flags])
        w.writeheader()
        for t in [early, ts, later]:
            w.writerow(dict.fromkeys(flags, True) | {"ts": t, "item_id": 2, "reference_gp": 2000})
    orders = tmp_path / "engine.json"
    orders.write_text(json.dumps(baseline))
    report = econ.run(
        clocks,
        tmp_path / "result",
        market=market,
        owner=market,
        catalogues=[],
        extension=None,
        engine_picks=orders,
        study=study,
    )
    if study != "regime":
        assert list(report["scenarios"]) == [
            "bid3-exit6-touch0.5",
            "bid3-exit6-touch1",
            "bid0.5-exit2-touch0.5",
        ]
    for case in report["scenarios"].values():
        assert set(case["statuses"]) == set(arms)
        assert all(case["statuses"][a] == {"unsized": 1, "order": 2} for a in arms[:-1])
        common = case[all_policies]
        assert set(common["arms"]) == set(arms)
        assert set(case["all_elapsed_watch_pair_bounds"]) == expected_comparisons
        for comparison in expected_comparisons:
            assert common["pairs"][comparison] == {
                "n": 2,
                "identical": 2,
                "wealth_delta_per_reserved_bounds": [0, 0],
            }
        assert common["arms"][arms[0]]["occupied_h"] > 0
        assert common["arms"][arms[0]]["opportunities"] == 2


def test_registered_forward_window_refuses_early_settlement_and_extends_an_empty_base(tmp_path):
    ts = econ.FORWARD_FIRST
    picks = tmp_path / "picks.csv"
    arms = ["identity", "identity_ta", "item", "engine"]

    def write_pick(clock):
        with picks.open("w") as out:
            columns = ["ts", "item_id", "reference_gp", *(a + "_watch" for a in arms[:-1])]
            writer = csv.writer(out)
            writer.writerow(columns)
            writer.writerow([clock, 2, 2000, True, True, True])

    for invalid in (0, ts - 3600, ts + 1, econ.FORWARD_STOP):
        write_pick(invalid)
        with pytest.raises(ValueError, match="registered test window"):
            econ.read_picks(picks, arms, forward=True)
    write_pick(econ.FORWARD_STOP - 3600)
    assert econ.read_picks(picks, arms, forward=True)[0] == [econ.FORWARD_STOP - 3600]
    write_pick(ts)
    initial, later = tmp_path / "before.db", tmp_path / "after.db"
    for path in (initial, later):
        with closing(db.connect(path)) as conn:
            db.migrate(conn)
            db.upsert_items(conn, [(2, "Cannonball", False, 100, None, None, 5)], ts - 1)
    engine_file = tmp_path / "engine.json"
    engine_file.write_text(json.dumps([{"ts": ts, "status": "abstained"}]))
    kwargs = dict(
        market=initial,
        owner=initial,
        catalogues=[],
        extension=later,
        engine_picks=engine_file,
        study="ta_identity_forward",
    )
    with closing(db.connect(later)) as conn:
        # One completed issue is insufficient until the entire registered week can settle.
        for tick in [ts, ts + 6 * 3600]:
            db.upsert_buckets(conn, "5m", tick, [(2, 2010.0, 40, 1940.0, 40)])
            db.record_fetch(conn, "5m", tick, tick + 305, 200, 1200)
    with pytest.raises(ValueError, match="closed tape through 2026-11-27"):
        econ.run(picks, tmp_path / "result", **kwargs)
    assert not (tmp_path / "result-result.json").exists()
    with closing(db.connect(later)) as conn:
        tick = econ.FORWARD_EXIT - econ.BUCKET_S
        db.upsert_buckets(conn, "5m", tick, [(2, 2010.0, 40, 1940.0, 40)])
        db.record_fetch(conn, "5m", tick, tick + 305, 200, 1200)
    result = econ.run(picks, tmp_path / "result", **kwargs)
    assert result["forward_picks_sha256"] == hashlib.sha256(picks.read_bytes()).hexdigest()
    assert len(result["folds"]) == 7
    assert result["folds"]["fold_7"]["start"] == "2026-11-26"
    primary = result["scenarios"]["bid3-exit6-touch0.5"]["all_four"]
    assert primary["arms"]["identity"]["occupied_minutes"] == 180
    assert primary["common_clocks"] == [ts]
    assert list(primary["fold_support"].values()) == [1, 0, 0, 0, 0, 0, 0]
