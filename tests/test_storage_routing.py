"""The web server initializes private storage before starting its single public writer."""

from contextlib import closing
from dataclasses import replace

from ge_advisor import db, fill_record
from ge_advisor.config import Config


def test_fill_record_cache_does_not_cross_two_account_paths_on_one_market(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "market.db", accounts_dir=tmp_path / "first")
    db.initialize_storage(cfg)
    other = replace(cfg, accounts_dir=tmp_path / "second")
    db.initialize_storage(replace(other, db_path=tmp_path / "fixture-market.db"))
    monkeypatch.setattr(fill_record, "_cached", None)
    # Identical clocks and empty event cursors would hit the same result if keyed by market.
    with (
        closing(db.account_connection(cfg)) as first,
        closing(db.account_connection(other)) as second,
    ):
        a = fill_record.load(first, 900, cfg)
        assert fill_record.load(first, 900, cfg) is a
        assert fill_record.load(second, 900, other) is not a
