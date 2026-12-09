import sys
from contextlib import closing

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ge_advisor import accounts, db, storage_backup, storage_split
from ge_advisor.accounts import AccessError, Registry
from ge_advisor.config import Config
from ge_advisor.web.account_access import add_routes
from ge_advisor.web.app import create_app


@pytest.fixture
def registry(tmp_path):
    made = []
    now = [5000]
    reg = Registry(tmp_path / "registry.db", clock=lambda: now[0], provision=made.append)
    reg.initialize()
    return reg, made, now


def test_first_visitor_never_gets_historical_owner_even_when_digest_was_preempted(registry):
    reg, made, _ = registry
    digest = "a" * 64
    visitor, recovery = reg.connect(digest)
    assert reg.device(visitor) == made[0] != "default"
    reg_token = reg.issue(visitor, "collector")
    with pytest.raises(AccessError):
        reg.connect(digest)
    bad_owner = reg.owner_claim()
    claim = reg.owner_claim()
    with pytest.raises(AccessError):
        reg.connect(digest, owner_claim=bad_owner)
    owner, owner_recovery = reg.connect(digest, owner_claim=claim)
    assert owner_recovery != recovery and reg.device(owner) == "default"
    assert reg.device(visitor) == reg.collector(reg_token) == made[0]
    assert reg.matches("default", digest) and not reg.matches(made[0], digest)
    assert len(made) == 1
    with pytest.raises(AccessError):
        reg.owner_claim()
    with pytest.raises(AccessError):
        reg.connect("b" * 64, owner_claim=claim)
    with pytest.raises(AccessError):
        reg.connect(digest)
    assert reg.connect(digest, device=owner) == (None, None)
    archived, _ = reg.redeem(recovery, "recovery")
    assert reg.device(archived) == made[0]


def test_pairing_rotation_expiry_recovery_and_distinct_credential_scopes(registry):
    reg, _, now = registry
    device, recovery = reg.connect("b" * 64)
    store = reg.device(device)
    collector = reg.issue(device, "collector")
    assert reg.collector(collector) == store and reg.device(collector) is None
    assert reg.collector(device) is None
    code = reg.issue(device, "pair")
    now[0] += 300
    with pytest.raises(AccessError):
        reg.redeem(code, "pair")
    first = reg.issue(device, "pair")
    current = reg.issue(device, "pair")
    with pytest.raises(AccessError):
        reg.redeem(first, "pair")
    phone, key = reg.redeem(current.lower(), "pair")
    assert key is None and reg.device(phone) == store
    with pytest.raises(AccessError):
        reg.redeem(current, "pair")
    long_lived = reg.issue(device, "recovery")
    with pytest.raises(AccessError):
        reg.redeem(recovery, "recovery")
    saved, replacement = reg.redeem(long_lived, "recovery")
    assert replacement != long_lived and reg.device(saved) == store
    assert (
        reg.device(device) is None
        and reg.device(phone) is None
        and reg.collector(collector) is None
    )
    reg.logout(saved)
    assert reg.device(saved) is None


def test_created_stores_are_rate_limited_with_no_twenty_account_ceiling(registry):
    reg, made, now = registry
    for i in range(21):
        if i in (10, 20):
            with pytest.raises(AccessError) as refusal:
                reg.connect(f"{i:064x}")
            assert refusal.value.status == 429
            now[0] += 3601
        session, _ = reg.connect(f"{i:064x}")
        assert reg.device(session) in made
    assert len(set(made)) == 21
    limited = Registry(reg.path, clock=lambda: now[0], max_accounts=21, provision=made.append)
    with pytest.raises(AccessError):
        limited.connect("d" * 64)


def test_deleting_visitors_preserves_the_hourly_signup_total(registry):
    from ge_advisor.accounts import SIGNUPS_PER_HOUR

    reg, _, now = registry
    for n in range(SIGNUPS_PER_HOUR):
        device, _ = reg.connect(f"{n:064x}")
        store = reg.device(device)
        reg.delete_visitor(device, store)
        reg.finish_deletion(store)
    with pytest.raises(AccessError) as error:
        reg.connect("f" * 64)
    assert error.value.status == 429
    now[0] += 3600
    reg.connect("f" * 64)


def test_named_clients_have_their_own_hourly_signups_under_a_higher_service_limit(registry):
    reg, made, now = registry
    digests = (f"{i:064x}" for i in range(100))

    def signup(client):
        return reg.connect(next(digests), client=client)

    for _ in range(3):
        signup("198.51.100.7")
    with pytest.raises(AccessError, match="your network") as refusal:
        signup("198.51.100.7")
    assert refusal.value.status == 429
    for i in range(27):
        signup(f"203.0.113.{i}")
    for client in ("192.0.2.1", None):  # the service backstop, then today's limit without one
        with pytest.raises(AccessError, match="temporarily unavailable"):
            signup(client)
    now[0] += 3601
    signup("198.51.100.7")
    assert len(made) == 31


@pytest.mark.parametrize(
    "values,key",
    [
        (["198.51.100.7"], "198.51.100.7"),
        ([" 198.51.100.7 "], "198.51.100.7"),
        (["::ffff:198.51.100.7"], "198.51.100.7"),
        (["2001:db8:1:2:3:4:5:6"], "2001:db8:1:2::/64"),
        (["2001:db8:1:2::9"], "2001:db8:1:2::/64"),
        ([], None),
        (["198.51.100.7", "203.0.113.1"], None),
        (["198.51.100.7, 203.0.113.1"], None),
        (["unknown"], None),
        ([""], None),
    ],
)
def test_client_key_accepts_one_address(values, key):
    from ge_advisor.web.account_access import client_key

    assert client_key(values) == key


def test_signup_route_limits_by_the_configured_header_only(registry):
    reg, made, _ = registry
    origin = {"Origin": "https://flipping.test"}
    unnamed = FastAPI()
    add_routes(unnamed, reg)
    named = FastAPI()
    add_routes(named, reg, "X-GE-Client")
    digests = (f"{i:064x}" for i in range(100))

    def signup(app, **headers):
        client = TestClient(app, base_url="https://flipping.test")
        return client.post(
            "/access/connect", json={"digest": next(digests)}, headers=origin | headers
        )

    for _ in range(3):
        assert signup(named, **{"X-GE-Client": "198.51.100.7"}).status_code == 200
    refused = signup(named, **{"X-GE-Client": "198.51.100.7"})
    assert (refused.status_code, refused.json()["error"]) == (
        429,
        "Too many new accounts from your network in the last hour. Try again later.",
    )
    # Without the header, or with one the gateway did not write, only the service limit applies.
    for app, headers in (
        (named, {}),
        (named, {"X-GE-Client": "forged"}),
        (unnamed, {"X-GE-Client": "198.51.100.7"}),
    ):
        assert signup(app, **headers).status_code == 200
    assert len(made) == 6


def test_browser_sessions_extend_on_use_at_most_once_a_day(registry):
    reg, _, now = registry
    token, _ = reg.connect("e" * 64)
    store = reg.device(token)
    assert reg.session(token) == (store, False)
    assert not reg.renew(token)
    for _ in range(4):  # a player who comes back every 60 days, well past the first 90
        now[0] += 60 * 86400
        assert reg.session(token) == (store, True)
        assert reg.renew(token)
        assert not reg.renew(token)
        assert reg.session(token) == (store, False)
    now[0] += accounts.DEVICE_SECONDS - 1
    assert reg.device(token) == store
    now[0] += 1
    assert reg.device(token) is None and reg.session(token) is None
    assert not reg.renew(token)
    assert reg.session(None) is None and not reg.renew("x" * 200)


def test_failed_provision_does_not_bind_identifier_or_issue_session(registry):
    reg, made, _ = registry

    def broken(_):
        raise OSError("fixture full")

    reg.provision = broken
    with pytest.raises(OSError):
        reg.connect("a" * 64)
    reg.provision = made.append
    session, _ = reg.connect("a" * 64)
    assert reg.device(session) == made[0]


def test_public_access_origin_cookie_and_secret_handling(registry):
    reg, made, _ = registry
    app = FastAPI()
    add_routes(app, reg)
    client = TestClient(app, base_url="https://flipping.test")
    other = TestClient(app, base_url="https://flipping.test")
    headers = {"Origin": "https://flipping.test"}
    digest = "d" * 64
    landing = client.get("/access")
    assert "GE Bridge" in landing.text and "Already connected on your PC?" in landing.text
    assert landing.headers["cache-control"] == "no-store" and not made
    assert client.post("/access/connect", json={"digest": digest}).status_code == 403
    assert (
        client.post(
            "/access/connect", json={"digest": digest}, headers={"Origin": "https://elsewhere.test"}
        ).status_code
        == 403
    )
    opened = client.post("/access/connect", json={"digest": digest}, headers=headers)
    assert opened.status_code == 200 and opened.json()["recovery"]
    cookie = opened.headers["set-cookie"]
    assert all(t in cookie for t in ("HttpOnly", "Secure", "SameSite=strict", "Path=/"))
    assert "Create pairing code" in client.get("/access").text
    assert (
        client.post("/access/check", json={"digest": "c" * 64}, headers=headers).status_code == 403
    )
    assert client.post("/access/check", json={"digest": digest}, headers=headers).status_code == 200
    assert (
        other.post("/access/connect", json={"digest": digest}, headers=headers).status_code == 403
    )
    pair = client.post("/access/pair", json={}, headers=headers).json()["pair"]
    assert other.post("/access/redeem", json={"code": pair}, headers=headers).status_code == 200
    assert other.post("/access/check", json={"digest": digest}, headers=headers).status_code == 200
    old = client.post("/access/collector", json={}, headers=headers).json()["collector"]
    assert reg.collector(old) == made[0]
    assert client.post("/access/revoke-collector", json={}, headers=headers).status_code == 200
    assert reg.collector(old) is None


def test_public_backup_restores_owner_registry_visitors_and_credentials_consistently(
    tmp_path, monkeypatch
):
    cfg = Config(db_path=tmp_path / "live/market.db")
    db.initialize_storage(cfg)
    primary = db.account_path(cfg)

    def provision(store):
        target = primary.parent / "visitors" / store / "default.db"
        target.parent.mkdir(parents=True)
        target.touch()
        storage_split._new_account(None, target, False)
        with closing(db._open_file(target)) as fresh:
            fresh.execute("PRAGMA journal_mode=WAL")

    reg = Registry(accounts.registry_path(cfg), provision=provision)
    reg.initialize()
    one, _ = reg.connect("b" * 64)
    token = reg.issue(one, "collector")
    store = reg.device(one)
    child = primary.parent / "visitors" / store / "default.db"
    with closing(db._open_file(child)) as c, c:
        c.execute("INSERT INTO settings VALUES('marker','private-before')")
    copy_file = storage_backup._write_copy

    def advance(reader, path):
        if path.name == "registry.db":
            reg.revoke_collector(one)
            with closing(db._open_file(child)) as c, c:
                c.execute("UPDATE settings SET value_json='private-after'")
        copy_file(reader, path)

    monkeypatch.setattr(storage_backup, "_write_copy", advance)
    bundle = tmp_path / "backup"
    storage_backup.backup(cfg, bundle)
    restored = Config(db_path=tmp_path / "restored/market.db")
    storage_backup.restore(restored, bundle)
    restored_registry = Registry(accounts.registry_path(restored))
    assert restored_registry.device(one) == restored_registry.collector(token) == store
    assert reg.collector(token) is None
    restored_child = db.account_path(restored).parent / "visitors" / store / "default.db"
    with closing(db._open_file(restored_child, "ro")) as c:
        # Each visitor store is copied on its own snapshot after the frozen registry, so a
        # write made meanwhile is included; the credentials are those of the freeze.
        assert c.execute("SELECT value_json FROM settings").fetchone()[0] == "private-after"
    with closing(db.account_connection(restored)) as owner:
        assert owner.execute("SELECT count(*) FROM settings").fetchone()[0] == 0
    (bundle / "accounts/visitors" / store / "default.db").unlink()
    with pytest.raises(ValueError, match="missing a registered visitor"):
        storage_backup.verify(bundle)


def test_local_owner_credentials_are_private_one_use_and_leave_existing_output_untouched(
    tmp_path, monkeypatch, capsys
):
    registry_path = tmp_path / "registry.db"
    output = tmp_path / "private"
    argv = [
        "accounts",
        "owner-claim",
        "--registry",
        str(registry_path),
        "--output",
        str(output),
        "--origin",
        "https://flipping.test",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    accounts.main()
    link = output.read_text().strip()
    assert output.stat().st_mode & 0o777 == 0o600 and link.startswith(
        "https://flipping.test/access#owner="
    )
    token = link.partition("#owner=")[2]
    assert token not in capsys.readouterr().out
    reg = Registry(registry_path)
    with pytest.raises(FileExistsError):
        accounts.main()
    with pytest.raises(AccessError):
        reg.owner_recovery()
    device, first_key = reg.connect("c" * 64, owner_claim=token)
    assert reg.device(device) == "default"
    recovered = tmp_path / "recovery"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "accounts",
            "owner-recovery",
            "--registry",
            str(registry_path),
            "--output",
            str(recovered),
        ],
    )
    accounts.main()
    key = recovered.read_text().strip()
    assert key != first_key and key not in capsys.readouterr().out
    assert recovered.stat().st_mode & 0o777 == 0o600
    with pytest.raises(AccessError):
        reg.redeem(first_key, "recovery")
    session, new_key = reg.redeem(key, "recovery")
    assert new_key and reg.device(device) is None and reg.device(session) == "default"


def test_public_connect_offers_same_tab_advice_and_account_controls(tmp_path):
    app = create_app(Config(db_path=tmp_path / "market.db"), run_ingest=False)

    @app.middleware("http")
    async def public_scope(request, call_next):
        request.state.public_accounts = True
        return await call_next(request)

    with TestClient(app) as client:
        page = client.get("/connect")
        flip = client.get("/flip")
    assert 'id="ge-dashboard-sync" src="/static/connect.js"' in flip.text
    assert page.status_code == 200
    assert 'data-public-account="1"' in page.text
    assert '<a href="/access">Account / Pair</a>' in page.text
    assert '<a href="/flip">Open trading advice</a>' in page.text
    assert "Keep Flip or Connect open" in page.text
