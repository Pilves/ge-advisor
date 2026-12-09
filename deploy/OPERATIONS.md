# Operating a deployment

Backups, restores, account access and rollbacks for a Docker Compose deployment. Releases and the
automatic updater are in [UPDATES.md](UPDATES.md).

## Data and backups

`GE_DB_PATH` names the market database (default in the container: `/data/ge-advisor.db`).
Compose mounts the `osrs-flipper_ge-data` volume at `/data`. The market file owns prices, mapping, buckets and feed state. The default private file is
`/data/accounts/default.db`. Set `GE_ACCOUNTS_DIR` to change its parent; include any custom
directory in a persistent volume. Each file tracks its own migration version. Requests open the
private file with a read-only attachment of the market. Ingest opens only the market.
The completed split journal beside the market records the pre-split rollback copy’s path.
The stopped development files under `~/.local/share/ge-advisor/` are separate.

To back up the running split application, reserve a new backup directory. The command pins one
consistent SQLite snapshot across the market and every account file, releases the writers and
then copies the snapshots. It checks each copy and records its SHA-256 checksum. A completed
set contains `market.db`, `accounts/*.db` and `backup.json`. On the public service the same
command creates a version-two set containing `registry.db` and each visitor’s
`accounts/visitors/<store>/default.db`. Restore these together to preserve account credentials
and their association with the right trade history. Earlier version-one sets remain restorable.
A directory left without that
manifest is incomplete. Keep the combined pre-split archive separately.

```sh
release=$(date -u +%Y%m%dT%H%M%SZ)
docker compose exec -T ge-advisor /app/.venv/bin/python -m ge_advisor.storage_backup create "/data/backup-$release"
docker compose cp "ge-advisor:/data/backup-$release" "$HOME/.local/share/ge-advisor/backups/backup-$release"
```

To restore a split backup, stop the application, preserve the current data files, then restore all
files from the same verified set. These commands assume the default Compose paths and that the
chosen `backup-$release` directory is already in the volume (use `docker compose cp` to put an
off-volume backup there first). The restore command requires unused target paths, checks the
manifest and each staged copy, and publishes the market file last. The matching pair can start
without its old cutover journal. With a custom `GE_ACCOUNTS_DIR`, preserve that directory
separately and mount its empty replacement before restoring. Leave the service stopped if an
offline restore is interrupted; preserve the incomplete result and retry with empty target paths.

```sh
docker compose stop ge-advisor
docker compose run --rm --no-deps --entrypoint /app/.venv/bin/python ge-advisor -m ge_advisor.storage_backup verify "/data/backup-$release"
docker compose run --rm -T --no-deps --entrypoint /app/.venv/bin/python ge-advisor - <<'PYTHON'
from pathlib import Path
import tempfile
root = Path("/data")
saved = Path(tempfile.mkdtemp(prefix="before-restore-", dir=root))
for name in ("ge-advisor.db", "ge-advisor.db-wal", "ge-advisor.db-shm",
             "ge-advisor.db-journal", "ge-advisor.db.split.json", "ge-advisor.db.split.lock",
             "account-registry.db", "account-registry.db-wal", "account-registry.db-shm",
             "account-registry.db-journal", "accounts"):
    path = root / name
    if path.exists():
        path.rename(saved / name)
print("Prior data preserved in", saved)
PYTHON
docker compose run --rm --no-deps --entrypoint /app/.venv/bin/python ge-advisor -m ge_advisor.storage_backup restore "/data/backup-$release"
docker compose up -d --no-build
```

## Public account access

To pair another device, open **Account / Pair** on a connected PC. Enter its five-minute code
at `/access` on the new device. Each code works once. The recovery key is for lost device access. Using it signs out all prior devices,
revokes the current collector token and gives you a replacement recovery key.

The historical owner can create a one-use setup link with `./deploy/owner-link` on the host.
Open the link from the private file on the RuneLite PC within 30 minutes and select the
historical account’s folder. Remove the file after use. If all owner
devices and the saved key are lost, the operator can replace the owner’s recovery key on the
server, then enter it in “Use a recovery key” on the public account page.

```sh
python -m ge_advisor.accounts owner-recovery --output /private/owner-recovery
```

A new browser claiming an already-linked folder needs pairing or recovery. Visitors can open
their own account before the historical owner is linked. Each active browser renews its
90-day session at most once per day. Visitors can delete their GE Advisor account under
**Account / Pair**. Deletion signs out all devices and removes the live store. Earlier release
backups can retain a copy until they rotate.

With the client address supplied by the deployment gateway, signups are limited to three per
address and thirty across the service per hour. Signups without a usable address pause after ten
accounts have been created across the service in the last hour. Pairing and returning devices do not consume this allowance.

## Roll back

To return to the previous **combined-file** image after the split, stop the service, preserve the
current pair for recovery, then restore the verified combined rollback copy as `GE_DB_PATH`.
The archived image will resume at that copy’s timestamp. All account writes and market updates
since then stay in the saved split pair; the previous image cannot apply them automatically.
The commands below use the default Compose paths and the `release` label saved at deployment.

```sh
docker compose stop ge-advisor
docker compose run --rm -T --no-deps --entrypoint /app/.venv/bin/python ge-advisor - <<'PYTHON'
import hashlib, json, os, shutil, tempfile
from pathlib import Path
root = Path("/data")
market = root / "ge-advisor.db"
journal = root / "ge-advisor.db.split.json"
state = json.loads(journal.read_text()) if journal.is_file() else {}
rollback = state.get("rollback")
source = Path(rollback) if rollback else None
if source is None or not source.is_file() or source.parent != root:
    raise SystemExit("Supply the verified off-volume combined backup instead")
with tempfile.NamedTemporaryFile(prefix="rollback-", dir=root, delete=False) as f:
    staged = Path(f.name)
    with source.open("rb") as original:
        shutil.copyfileobj(original, f)
    f.flush()
    os.fsync(f.fileno())
with staged.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != state["rollback_sha256"]:
        staged.unlink()
        raise SystemExit("Rollback checksum mismatch; current files were preserved")
saved = Path(tempfile.mkdtemp(prefix="saved-split-", dir=root))
for path in (market, root / "ge-advisor.db-wal", root / "ge-advisor.db-shm",
             root / "ge-advisor.db-journal", root / "accounts", journal, root / "ge-advisor.db.split.lock",
             root / "account-registry.db", root / "account-registry.db-wal",
             root / "account-registry.db-shm", root / "account-registry.db-journal"):
    if path.exists():
        path.rename(saved / path.name)
staged.rename(market)
print("Preserved split files in", saved)
PYTHON
docker tag "osrs-flipper-ge-advisor:verified-$release" osrs-flipper-ge-advisor:latest
docker compose up -d --no-build
```

A fresh split installation has no combined rollback file. A restored split backup may also lack
the cutover journal. In those cases, restoring a combined image requires the off-volume combined
backup from before deployment. An interruption before the market commit leaves the authoritative
combined file in place; the old image can reopen it. To roll back between two split-capable
releases, restore the matching split backup set and its tagged image.
