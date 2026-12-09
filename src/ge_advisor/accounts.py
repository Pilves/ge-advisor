"""Local registry for public devices, collector credentials and one-use desktop/phone pairing."""

import argparse
import hashlib
import os
import re
import secrets
import time
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from . import db
from .config import Config, load_config

DEVICE_COOKIE = "__Host-ge-device"
# A browser session lasts this long after its last use; using it extends it, at most once a day.
# No absolute maximum: a linked folder cannot sign in a new browser, so a hard cap would lock out
# a player without a recovery key or a second device.
DEVICE_SECONDS = 90 * 86400
RENEW_AFTER_SECONDS = 86400
REGISTRY_ID = 0x47455231
_DIGEST = re.compile(r"[a-f0-9]{64}")
_PAIR_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
# New accounts per hour: across the service when the client is unknown; per client, and across
# the service, when the gateway names the client.
SIGNUPS_PER_HOUR = 10
SIGNUPS_PER_CLIENT_HOUR = 3
SIGNUPS_PER_HOUR_NAMED = 30


def registry_path(cfg: Config) -> Path:
    return cfg.db_path.resolve().with_name("account-registry.db")


class AccessError(ValueError):
    def __init__(self, message, status=403):
        super().__init__(message)
        self.status = status


def _key(kind, value):
    if not isinstance(value, str) or not 1 <= len(value) <= 100 or not value.isascii():
        return None
    if kind == "pair":
        value = value.replace("-", "").upper()
    return hashlib.sha256((kind + "/" + value).encode()).digest()


def _checked_digest(value):
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise AccessError("Choose a GE Bridge account folder.", 400)
    return value


class Registry:
    def __init__(
        self,
        path: Path,
        *,
        allow_registration=True,
        max_accounts=None,
        clock=time.time,
        provision=None,
    ):
        self.path = Path(path)
        self.allow_registration = allow_registration
        self.max_accounts = max_accounts
        self.clock = clock
        self.provision = provision
        # Client -> recent signup times. In memory only: a restart forgets them, the service
        # limit is in the registry.
        self.signups = {}

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        with closing(db._open_file(self.path)) as conn, conn:
            # Refuse to change even the journal mode of a mistaken market or private store.
            app = conn.execute("PRAGMA application_id").fetchone()[0]
            if app not in (0, REGISTRY_ID):
                raise ValueError("Expected a public account registry")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            app = conn.execute("PRAGMA application_id").fetchone()[0]
            if app == REGISTRY_ID:
                if conn.execute("PRAGMA user_version").fetchone()[0] != 1:
                    raise ValueError("Expected a public account registry")
            else:
                if app or conn.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                    raise ValueError("Expected a public account registry")
                conn.execute(
                    "CREATE TABLE accounts (store TEXT PRIMARY KEY, folder_digest TEXT UNIQUE,"
                    "created INTEGER NOT NULL) STRICT"
                )
                conn.execute(
                    "CREATE TABLE credentials (token BLOB PRIMARY KEY,kind TEXT NOT NULL,"
                    "store TEXT NOT NULL REFERENCES accounts,expires INTEGER,"
                    "created INTEGER NOT NULL) STRICT"
                )
                conn.execute("CREATE INDEX credentials_store ON credentials(store,kind,created)")
                conn.execute("INSERT INTO accounts VALUES ('default',NULL,0)")
                conn.execute(f"PRAGMA application_id={REGISTRY_ID}")
                conn.execute("PRAGMA user_version=1")
            # Additive to the v1 registry so an earlier release can still open it on rollback.
            conn.execute(
                "CREATE TABLE IF NOT EXISTS deleted_visitors (store TEXT PRIMARY KEY, "
                "created INTEGER NOT NULL, pending INTEGER NOT NULL) STRICT"
            )

    @contextmanager
    def _write(self):
        with closing(db._open_file(self.path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM credentials WHERE expires<=?", (int(self.clock()),))
            yield conn
            conn.execute(
                "DELETE FROM deleted_visitors WHERE pending=0 AND created<=?",
                (int(self.clock()) - 3600,),
            )

    def _lookup(self, conn, kind, token):
        key = _key(kind, token)
        if key is None:
            return None
        row = conn.execute(
            "SELECT store FROM credentials WHERE token=? AND kind=? "
            "AND (expires IS NULL OR expires>?)",
            (key, kind, int(self.clock())),
        ).fetchone()
        return row[0] if row else None

    def _resolve(self, kind, token):
        if not token:
            return None
        with closing(db._open_file(self.path, "ro")) as conn:
            return self._lookup(conn, kind, token)

    def device(self, token):
        return self._resolve("device", token)

    def session(self, token):
        """(store, whether the session is due for renewal) for a live browser session, or None."""
        key = _key("device", token) if token else None
        if key is None:
            return None
        now = int(self.clock())
        with closing(db._open_file(self.path, "ro")) as conn:
            row = conn.execute(
                "SELECT store, expires FROM credentials WHERE token=? AND kind='device' "
                "AND expires>?",
                (key, now),
            ).fetchone()
        return row and (row[0], row[1] - now <= DEVICE_SECONDS - RENEW_AFTER_SECONDS)

    def renew(self, token):
        """Extend a browser session last extended over a day ago. True if it was extended."""
        key = _key("device", token) if token else None
        if key is None:
            return False
        with self._write() as conn:
            now = int(self.clock())
            return (
                conn.execute(
                    "UPDATE credentials SET expires=? WHERE token=? AND kind='device' "
                    "AND expires>? AND expires<=?",
                    (now + DEVICE_SECONDS, key, now, now + DEVICE_SECONDS - RENEW_AFTER_SECONDS),
                ).rowcount
                == 1
            )

    def use_device(self, token):
        """Resolve a browser request and report whether its cookie needs a fresh expiry."""
        store, due = self.session(token) or (None, False)
        if not due:
            return store, False
        if self.renew(token):
            return store, True
        # Another request may have renewed or revoked the session between lookup and update.
        return self.device(token), False

    def collector(self, token):
        return self._resolve("collector", token)

    def matches(self, store, digest):
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            return False
        with closing(db._open_file(self.path, "ro")) as conn:
            return (
                conn.execute(
                    "SELECT 1 FROM accounts WHERE store=? AND folder_digest=?", (store, digest)
                ).fetchone()
                is not None
            )

    def _issue(self, conn, kind, store, seconds=None):
        now = int(self.clock())
        if kind == "device":
            # Keep the newest 15 existing sessions, plus the device being issued now.
            conn.execute(
                "DELETE FROM credentials WHERE token IN (SELECT token FROM credentials "
                "WHERE store=? AND kind='device' ORDER BY created DESC,rowid DESC "
                "LIMIT -1 OFFSET 15)",
                (store,),
            )
        else:
            conn.execute("DELETE FROM credentials WHERE store=? AND kind=?", (store, kind))
        token = secrets.token_urlsafe(32)
        if kind == "pair":
            code = "".join(secrets.choice(_PAIR_ALPHABET) for _ in range(8))
            token = code[:4] + "-" + code[4:]
        conn.execute(
            "INSERT INTO credentials VALUES(?,?,?,?,?)",
            (_key(kind, token), kind, store, now + seconds if seconds else None, now),
        )
        return token

    def owner_claim(self):
        with self._write() as conn:
            if conn.execute("SELECT folder_digest FROM accounts WHERE store='default'").fetchone()[
                0
            ]:
                raise AccessError("The historical account has already been linked.", 409)
            return self._issue(conn, "claim", "default", 1800)

    def owner_recovery(self):
        with self._write() as conn:
            bound = conn.execute(
                "SELECT folder_digest FROM accounts WHERE store='default'"
            ).fetchone()
            if not bound[0]:
                raise AccessError("Link the historical account before recovering it.", 409)
            return self._issue(conn, "recovery", "default")

    def connect(self, digest, *, device=None, owner_claim=None, client=None):
        """`client`: the address the gateway reported for this request, if any."""
        digest = _checked_digest(digest)
        with self._write() as conn:
            found = conn.execute(
                "SELECT store FROM accounts WHERE folder_digest=?", (digest,)
            ).fetchone()
            known = self._lookup(conn, "device", device)
            if owner_claim:
                if self._lookup(conn, "claim", owner_claim) != "default":
                    raise AccessError("The owner setup link is invalid or has expired.")
                # Even if someone registered this identifier first, their existing store and all
                # its credentials stay isolated. Never upgrade a visitor's device to owner access.
                conn.execute(
                    "UPDATE accounts SET folder_digest=NULL WHERE folder_digest=?", (digest,)
                )
                conn.execute("UPDATE accounts SET folder_digest=? WHERE store='default'", (digest,))
                conn.execute("DELETE FROM credentials WHERE kind='claim'")
                return self._new_device(conn, "default", recovery=True)
            if found:
                if known == found[0]:
                    return None, None
                raise AccessError(
                    "This folder is already linked. Use a pairing code or recovery key."
                )
            if known:
                raise AccessError("This browser is linked to another account. Sign out first.", 409)
            now = int(self.clock())
            count, recent = conn.execute(
                "SELECT count(*), count(*) FILTER (WHERE created>?) "
                "FROM accounts WHERE store!='default'",
                (now - 3600,),
            ).fetchone()
            recent += conn.execute(
                "SELECT count(*) FROM deleted_visitors WHERE created>?", (now - 3600,)
            ).fetchone()[0]
            if (
                not self.allow_registration
                or (self.max_accounts is not None and count >= self.max_accounts)
                or recent >= (SIGNUPS_PER_HOUR if client is None else SIGNUPS_PER_HOUR_NAMED)
            ):
                raise AccessError("New accounts are temporarily unavailable.", 429)
            # Safe without a lock: every caller holds the registry's write transaction here.
            self.signups = {
                k: kept
                for k, times in self.signups.items()
                if (kept := [t for t in times if t > now - 3600])
            }
            if client is not None and len(self.signups.get(client, ())) >= SIGNUPS_PER_CLIENT_HOUR:
                raise AccessError(
                    "Too many new accounts from your network in the last hour. Try again later.",
                    429,
                )
            if self.provision is None:
                raise AccessError("Private account storage is unavailable.", 503)
            store = secrets.token_hex(16)
            conn.execute("INSERT INTO accounts VALUES(?,?,?)", (store, digest, now))
            self.provision(store)
            if client is not None:
                self.signups.setdefault(client, []).append(now)
            return self._new_device(conn, store, recovery=True)

    def _new_device(self, conn, store, *, recovery=False):
        session = self._issue(conn, "device", store, DEVICE_SECONDS)
        key = self._issue(conn, "recovery", store) if recovery else None
        return session, key

    def issue(self, device, kind):
        if kind not in {"pair", "collector", "recovery"}:
            raise ValueError("Unknown credential kind")
        with self._write() as conn:
            store = self._lookup(conn, "device", device)
            if store is None:
                raise AccessError("Connect this browser first.", 401)
            return self._issue(conn, kind, store, 300 if kind == "pair" else None)

    def redeem(self, value, kind):
        if kind not in {"pair", "recovery"}:
            raise ValueError("Unknown credential kind")
        with self._write() as conn:
            store = self._lookup(conn, kind, value)
            if store is None:
                raise AccessError("The code or recovery key is invalid or has expired.")
            conn.execute("DELETE FROM credentials WHERE token=?", (_key(kind, value),))
            if kind == "recovery":
                conn.execute(
                    "DELETE FROM credentials WHERE store=? "
                    "AND kind IN ('device','pair','collector')",
                    (store,),
                )
            return self._new_device(conn, store, recovery=kind == "recovery")

    def delete_visitor(self, device, store):
        """Revoke all access before erasing the store. A restart retries unfinished erasures."""
        with self._write() as conn:
            if self._lookup(conn, "device", device) != store or not store:
                raise AccessError("Connect this browser first.", 401)
            if not re.fullmatch("[0-9a-f]{32}", store):
                raise AccessError("The historical account cannot be deleted here.", 403)
            conn.execute(
                "INSERT INTO deleted_visitors SELECT store,created,1 FROM accounts WHERE store=?",
                (store,),
            )
            conn.execute("DELETE FROM credentials WHERE store=?", (store,))
            conn.execute("DELETE FROM accounts WHERE store=?", (store,))

    def pending_deletions(self):
        with closing(db._open_file(self.path, "ro")) as conn:
            return [
                r[0] for r in conn.execute("SELECT store FROM deleted_visitors WHERE pending=1")
            ]

    def finish_deletion(self, store):
        with self._write() as conn:
            # Count a recent signup until its original hour expires, even after deletion.
            conn.execute("UPDATE deleted_visitors SET pending=0 WHERE store=?", (store,))

    def logout(self, device):
        with self._write() as conn:
            conn.execute(
                "DELETE FROM credentials WHERE token=? AND kind='device'", (_key("device", device),)
            )

    def revoke_collector(self, device):
        with self._write() as conn:
            store = self._lookup(conn, "device", device)
            if store is None:
                raise AccessError("Connect this browser first.", 401)
            conn.execute("DELETE FROM credentials WHERE store=? AND kind='collector'", (store,))


def main():
    parser = argparse.ArgumentParser(
        description="Save an operator-only owner credential privately."
    )
    parser.add_argument("command", choices=("owner-claim", "owner-recovery"))
    parser.add_argument("--origin", default="")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--registry", type=Path)
    args = parser.parse_args()
    if args.command == "owner-claim":
        url = urlsplit(args.origin)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            parser.error("--origin must be an HTTPS origin for the one-time owner link")
    reg = Registry(args.registry or registry_path(load_config()))
    reg.initialize()
    fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            if args.command == "owner-claim":
                f.write(f"https://{url.netloc}/access#owner={reg.owner_claim()}\n")
            else:
                f.write(reg.owner_recovery() + "\n")
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise
    print("Owner credential saved to the selected private file.")


if __name__ == "__main__":
    main()
