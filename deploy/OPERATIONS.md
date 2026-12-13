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

A backup pins a common SQLite snapshot of the market, private accounts, registry and
visitor list. It then releases the writers and copies each visitor store using its own
consistent snapshot. Deletion waits until all copies finish. The backup verifies the
files and records their SHA-256 checksums in `backup.json`. An incomplete set can lack
that manifest, so verify a set before attempting a restore.

Each set includes `market.db` and `accounts/*.db`. Version two adds `registry.db` and each
visitor’s `accounts/visitors/<store>/default.db`. Restore them together to preserve the
link between credentials and trade history. Version-one sets remain restorable. Keep
any combined pre-split archive separately.

```sh
umask 077
release=$(date -u +%Y%m%dT%H%M%SZ)
folder="$HOME/.local/share/ge-advisor/backups/$release"
mkdir -p "$folder"
docker compose exec -T ge-advisor ge-advisor backup create "/data/backup-$release"
docker compose exec -T ge-advisor ge-advisor backup verify "/data/backup-$release"
docker compose cp "ge-advisor:/data/backup-$release" "$folder/set"
```

The copy under `/data` uses space until removed. Keep the off-volume set private because
it includes the account registry. The updater writes directly outside the data volume
and keeps the last three verified predeployment sets.

For an operator-managed release use [rollback](UPDATES.md#roll-back). For a manual
restore, the following commands use the default paths and the exact local image serving
the private app. They verify the off-volume backup, restore into a **fresh** volume, and
leave the active services and original volume untouched. Set `folder` to the directory
containing `set/backup.json`.

```sh
set -eu
image=$(docker inspect -f '{{.Image}}' "$(docker compose ps -q ge-advisor)")
docker run --rm --pull=never --network=none --user=0 -v "$folder:/backup:ro" \
  "$image" backup verify /backup/set
fresh=$(docker volume create)
echo "Restoring into $fresh"
docker run --rm --pull=never --network=none --user=0 -v "$folder:/backup:ro" \
  -v "$fresh:/data" "$image" backup restore /backup/set --owner 10001:10001
```

Switch only after a successful restore. On a standalone installation stop both services,
set `GE_DATA_VOLUME` to the printed volume and `GE_ADVISOR_IMAGE` to the matching
release tag in the Compose environment, then run `docker compose up -d --no-build`.
Keep the original volume for more recent writes. On interruption, preserve the
incomplete volume for investigation and retry with another empty volume.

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
(umask 077 && set -C && docker compose exec -T ge-public ge-advisor owner-recovery --output - > "$HOME/owner-recovery.txt")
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

The Rust and Python services use the same database schemas. For a managed release,
[select the previous image and Compose definition](UPDATES.md#roll-back) with the
current volume to retain account writes. Use the verified backup only when data
restoration is intentional. A backup restore moves the visible state back to the
backup timestamp.
