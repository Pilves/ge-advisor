import hashlib
import json

from ml import ranker_refit as ranker


def candidate(ts):
    return {
        "ts": ts,
        "qty": 700,
        "bid": 100,
        "unit_profit": 7,
        "rank_ep": 4500,
        "e_buy_rank": 475,
        "e_sell_rank": 610,
        "touch_rate_buy": 600,
        "touch_rate_sell": 620,
        "margin_fraction": 0.07,
        "vol_ratio": 1.2,
    }


def test_sealed_issue_requires_verified_local_publication():
    model = ranker.load_ranker("sealed")
    start = ranker.DAYS["sealed"]
    witnessed = 1795144743
    row = candidate(start)
    score = model.score(row)
    assert score is not None
    assert model.score_at(candidate(start - 1), start - 1, allow_retrospective=True) is None
    assert model.score_at(row, start, allow_retrospective=True) == score
    assert model.score_at(row, start) is None
    assert model.score_at(candidate(witnessed), witnessed) is None  # strictly before each issue
    assert model.score_at(candidate(witnessed), witnessed, allow_retrospective="yes") is None
    assert model.score_at(candidate(witnessed + 1), witnessed + 1) == score
    assert model.score_at(candidate(witnessed - 1), witnessed + 1) is None
    first_hour = start + 4 * 3600
    assert model.score_at(candidate(first_hour - 3600), first_hour - 3600) is None
    assert model.score_at(candidate(first_hour), first_hour) == score
    # Manually assembling a ranker, even with a real manifest, cannot attest its weight bytes.
    manual = ranker.Ranker({"base": 1, "trees": [[[0]]] * 40}, model.manifest)
    assert manual.score_at(candidate(first_hour), first_hour) is None
    assert model.score_at({**candidate(first_hour), "vol_ratio": None}, first_hour) is None


def test_no_witness_for_other_bytes_or_validation_fit_timestamp(tmp_path, monkeypatch):
    # A synthetic well-formed local validation bundle has a digest pin and an early fitted_utc.
    # Neither proves when it existed. Exercise the real loader, without reading market data.
    folder = tmp_path / "validation"
    folder.mkdir()
    weights = json.dumps({"base": 1, "trees": [[[0]]] * 40}).encode()
    model_hash = hashlib.sha256(weights).hexdigest()
    start = ranker.DAYS["validation"]
    manifest = json.dumps(
        {
            "phase": "validation",
            "fit_day": start,
            "label_cutoff_exclusive": start - 7200,
            "fitted_utc": "2026-11-10T12:00:00+00:00",
            "format": ranker.FORMAT,
            "observations_retrieved_after_cutoff": True,
            "ranker_sha256": model_hash,
        }
    ).encode()
    (folder / "ranker.json").write_bytes(weights)
    (folder / "manifest.json").write_bytes(manifest)
    (folder / "pin.json").write_text(
        json.dumps(
            {
                "ranker_sha256": model_hash,
                "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            }
        )
    )
    model = ranker.load_ranker("validation", tmp_path, allow_reconstructed=True)
    assert model.score_at(candidate(start - 1), start - 1, allow_retrospective=True) is None
    assert model.score_at(candidate(start), start, allow_retrospective=True) == 1
    late = ranker.DAYS["sealed"] + 86400
    assert model.score_at(candidate(late), late) is None
    assert model.score_at({}, start, allow_retrospective=True) is None

    # A genuine future publication must bind both artifact digests and use a strict boundary.
    published = start + 2 * 86400
    hashes = (hashlib.sha256(manifest).hexdigest(), model_hash)
    monkeypatch.setitem(ranker.LOCAL_PUBLICATIONS, hashes, published)
    witnessed = ranker.load_ranker("validation", tmp_path, allow_reconstructed=True)
    assert witnessed.score_at(candidate(published), published) is None
    assert witnessed.score_at(candidate(published + 1), published + 1) == 1
