# Updating ge-advisor on the host

After initial installation, push the change to the reviewed `main` branch. The host checks every five minutes. For an immediate check, run `systemctl --user start ge-advisor-update.service`. Follow the result with `journalctl --user -u ge-advisor-update.service -n 80`.

The host fetches the exact main commit into its own bare Git repository. The host timer is
the sole deployment trigger. It ignores feature branches. The source checks include Rust
formatting, Clippy, workspace tests, Ruff, Node and the Python suite twice. The second
pass uses the compiled Rust engine through the study wheel. Dependencies are locked and
the test steps run without networking. The CI job has no live volumes, SSH keys, Docker
socket or account data. The release image carries its full Git revision. A newer main
during the build cancels the pending promotion.

The updater verifies a matched account and market backup outside the live volume before
stopping either service. The active image's backup utility discovers the account registry
and visitor stores. Both services must start on the same image and named `/data` volume.
Mount the volume root at `/data`. Custom storage paths inside that volume are supported.
Separate mounts beneath `/data` and Docker volume subpaths are rejected because a backup
container would see different files. The updater keeps the previous image under its own
revision tag. If you override `GE_RELEASE_PORTS`, set two distinct loopback ports in
private,public order.

The updater pins the running services' `GE_DB_PATH` and `GE_ACCOUNTS_DIR` alongside
the volume. A Rust promotion brings up `ge-public` first, with `--no-deps` so the old
private writer stays up. The public readiness check normally requires fresh feeds. If
the old writer is unreachable or reports the same stale feed, a valid public freshness
report allows a repair to proceed. A missing or malformed public response blocks the
switch.

The updater then stops the old private service before starting the new writer. On
rollback it stops both services and restarts the pair together, so a restored market
can start receiving prices immediately. Both health checks must pass. A Rust writer
must also receive fresh `/latest` data after the handoff. The revision, image ID,
volume and storage paths must all agree. A failed source check or backup leaves
the running services in place. A failed build also writes `failed.json` in the release
directory. Every poll retries the newest main. A healthy release removes the file. A
failure during the switch pauses automatic promotions. Inspect the logs and use rollback
if needed, including when the public and private versions differ.

A revision that changes only documentation (`*.md` outside `src/` and `crates/`), `research/`, `ml/`, `tests/`, `recon/`, `public/` or the hand-installed units under `deploy/` changes nothing in the image, the Compose definitions or the collector script. The updater then builds nothing and leaves both services running. It records the revision and the live revision it was compared with in `checked.json` in the release directory and logs it once. The next revision that changes anything else is released as usual, with every change since the live revision.

## First Rust promotion

Existing installations need the new host updater **before** the Rust change reaches
`main`. The Rust image has no Python interpreter or shell. The host updater selects
the backup and restore commands using each image's `io.ge-advisor.runtime` label.
It can also run the previous Python image's tools during rollback. Use the reviewed
checkout and install the single file while the update service is idle.

```sh
install -Dm755 deploy/update.py "$HOME/.local/bin/ge-advisor-update"
```

Keep the previous image and verify that the SQL migrations still match the running
release. The promotion is complete. The rehearsal scripts below were removed with the
Python application (DECISIONS 219). The `archive/python-app` tag keeps them. On a
development host, they used a checkpointed market copy and two local image tags to
rehearse startup, health checks, backup and rollback. They created disposable volumes
and ran with the network disabled.

```sh
uv run --frozen --group ml python -m scripts.rust_release_smoke "$snapshot" \
    --image "$candidate" --previous "$previous"
```

For a full Compose rehearsal the two images must carry their source commit labels
and both commits must be available in the checkout. The following test runs the updater
in a separate, disconnected project, checks the public service while the old writer
is still up, and exercises rollback on the same volume and on a fresh restore.
Add `--custom-storage` for separate market and account directories or
`--nested-storage` for a market file inside the account directory.

```sh
uv run --frozen --group ml python -m scripts.rust_switch_smoke "$snapshot" \
    --image "$candidate" --previous "$previous"
```

To test actual ingestion before promotion, use the same local images, a checkpointed
market and a trusted `libfaketime.so.1` built for Debian trixie and the image architecture.
The script starts an isolated loopback replay from the Python image, mounts a copy
of the library in the candidate containers and advances only their wall clocks.
It starts the writer with an empty volume, returns a deliberate `/latest` error,
checks that the updater requires a fresh receipt, then checks the retry, public
reader, writer exclusion and stored rows. It needs no live volume or Wiki connection.
The supplied library executes in the disposable test processes. Keep it out of both
release images.

```sh
uv run --frozen --group ml python -m scripts.rust_ingest_smoke "$snapshot" \
    --image "$candidate" --previous "$previous" --clock-library "$clock_library"
```

After the promotion, inspect the two loopback endpoints, container health, feed
freshness and ingestion logs over 48 hours before retiring the reference services.
An offline rehearsal covers startup and data compatibility only.

```sh
curl -fsS http://127.0.0.1:8710/healthz
curl -fsS http://127.0.0.1:8711/healthz
docker compose ps
docker compose logs --since 15m ge-advisor ge-public
docker compose exec -T ge-advisor ge-advisor quality
```

## Install once

First start the verified, labelled release using the two-service production Compose file. It must accept `GE_ADVISOR_IMAGE` and `GE_DATA_VOLUME`. The image must carry the full 40-character `org.opencontainers.image.revision` label. The user running the timer needs Docker Compose and read access to the existing Git origin over SSH. It must already trust the host key. Private and public listen on loopback ports 8710 and 8711. The app's SQLite paths belong under the named data volume.

From the reviewed checkout on the host, install the host-owned updater and enable its timer.

```sh
install -Dm755 deploy/update.py "$HOME/.local/bin/ge-advisor-update"
install -Dm644 deploy/ge-advisor-update.service "$HOME/.config/systemd/user/ge-advisor-update.service"
install -Dm644 deploy/ge-advisor-update.timer "$HOME/.config/systemd/user/ge-advisor-update.timer"
systemctl --user daemon-reload
systemctl --user enable --now ge-advisor-update.timer
systemctl --user start ge-advisor-update.service
```

Existing user services on the host use a persistent user manager. Keep deployment-specific Compose settings in `~/.config/ge-advisor/release.env` with mode 0600 if needed. Both ordinary and immediate timer runs use that file. The release checkout is a temporary Git export. Redeploy changes to the host-owned updater itself by repeating the install commands.

### Restart a hung service

Compose restarts a container only when its process exits. A process that hangs stays marked
unhealthy and keeps serving errors. Every minute the watchdog restarts any container that Docker
reports unhealthy in the `osrs-flipper` project. It skips a container it has already restarted in
the last 15 minutes and does nothing while an update is running. Before each restart it saves the
container's logs and thread stacks under `~/.local/share/ge-advisor/incidents/`. The stacks need
gdb and passwordless sudo, and the restart happens even without them. The image's binary is
stripped, so the stacks hold raw addresses, which `maps.txt` lets you resolve against an
unstripped build of the same commit.

```sh
install -Dm755 deploy/watchdog.sh "$HOME/.local/bin/ge-advisor-watchdog"
install -Dm644 deploy/ge-advisor-watchdog.service "$HOME/.config/systemd/user/ge-advisor-watchdog.service"
install -Dm644 deploy/ge-advisor-watchdog.timer "$HOME/.config/systemd/user/ge-advisor-watchdog.timer"
systemctl --user daemon-reload
systemctl --user enable --now ge-advisor-watchdog.timer
```

### Keep the installed private collector current

On the host that already runs the private RuneLite collector, create this opt-in marker once.
The next poll updates the fixed `~/.local/share/ge-advisor/fu_bridge.py` from the verified
application revision. A healthy upgrade or rollback then selects the matching script. The
minute timer picks it up on its next run. If its contents change, the updater also restarts an
enabled, currently running `ge-advisor-follow.service`. A stopped follower stays stopped.

```sh
mkdir -p "$HOME/.local/share/ge-advisor/releases"
touch "$HOME/.local/share/ge-advisor/releases/manage-private-collector"
```

If `GE_RELEASE_STATE` is customized, put the marker in that directory. Remove the marker to
return to manual collector updates. Browser-only and test deployments can use the updater
without this marker.

## Roll back

On the host, run the command below to select the previous verified image and Compose definition with the current data volume. This preserves account writes received since deployment. Automatic promotions stay paused.

```sh
~/.local/bin/ge-advisor-update rollback
```

After rolling back to a Python release, use that revision's `deploy/owner-link`
and recovery instructions. The Python image exposes the account tools through
`/app/.venv/bin/python -m ge_advisor.accounts`. Keep the updated host updater
in place because it supports both release formats.

If an incompatible schema also requires the previous backup, use `~/.local/bin/ge-advisor-update rollback --restore-data`. This explicitly returns the **visible state** to the backup timestamp. The updater restores into a new named volume and prints the volume retaining all newer writes. Preserving that volume permits separate recovery of later activity. Manually starting Compose after this operation requires the selected volume from `~/.local/share/ge-advisor/releases/volume`. The updater always picks it up on its own.

Run `~/.local/bin/ge-advisor-update resume` when both services are healthy and the intended revision is on main. The command rechecks both services and waits for a new successful `/latest` poll from a running Rust writer before lifting the pause. It then retries the current head. Manual invocations should use the same environment as the unit if its settings were customized. `previous.json` inside the private release directory records the previous image, volume and backup path. The latest three complete predeployment backups are retained; the updater never removes data volumes. Existing backups elsewhere are unaffected. If a feed outage holds `/healthz` at HTTP 503, investigate the feed and inspect both local services before resuming.

## Backup

Every night at 05:20 `ge-advisor-backup.timer` makes a verified copy of all accounts and the
market with the running image's own `backup create`, and keeps the newest three in
`~/.local/share/ge-advisor/backups/daily/`. They are on the same disk as the live data, so they
help against a mistake or a damaged file, not against a lost disk.

```sh
install -Dm755 deploy/backup.sh "$HOME/.local/bin/ge-advisor-backup"
install -Dm644 -t "$HOME/.config/systemd/user" deploy/ge-advisor-backup.service deploy/ge-advisor-backup.timer
systemctl --user daemon-reload && systemctl --user enable --now ge-advisor-backup.timer
```

To restore a copy, use a new empty volume, never the live one:

```sh
docker volume create ge-restore
docker run --rm --network=none --user=0 -e GE_DB_PATH=/data/ge-advisor.db -v ge-restore:/data \
  -v "$HOME/.local/share/ge-advisor/backups/daily/<copy>:/backup:ro" <image> backup restore /backup/set --owner 10001:10001
```
