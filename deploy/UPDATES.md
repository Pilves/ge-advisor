# Updating ge-advisor on the host

After initial installation, push the change to the reviewed `main` branch. The host checks every five minutes. For an immediate check, run `systemctl --user start ge-advisor-update.service`. Follow the result with `journalctl --user -u ge-advisor-update.service -n 80`.

The host fetches the exact main commit into its own bare Git repository. It builds the source CI stage with locked dependencies, runs Ruff, the Node tests and the Python suite with the ML and PowerShell runtimes available and networking disabled, then builds the release image with its full Git revision. No Docker socket, host files, SSH keys, synthetic account or live storage are mounted in the source CI job. The release stops if a newer main arrives during the build. The host timer is the sole deployment trigger.

The updater verifies a matched account and market backup outside the live volume before it stops either service. The active image's backup utility discovers the account registry and visitor stores. Both services must run on the same image and named `/data` volume. The previous image receives an immutable revision tag. The new private and public services must each pass their loopback health check and match the requested image ID, full revision and volume. A failed source check or backup leaves the running services in place. A failed source check or image build also writes `failed.json` in the release directory, naming the revision, the step and the time; every poll retries the newest main, and a healthy release removes the file. A failed or interrupted cutover pauses future promotions and leaves the received data available.

A revision that changes only documentation (`*.md` outside `src/`), `research/`, `ml/`, `tests/`, `recon/`, `public/` or the hand-installed units under `deploy/` changes nothing in the image, the Compose definitions or the collector script. The updater then builds nothing and leaves both services running. It records the revision and the live revision it was compared with in `checked.json` in the release directory and logs it once. The next revision that changes anything else is released as usual, with every change since the live revision.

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

If an incompatible schema also requires the previous backup, use `~/.local/bin/ge-advisor-update rollback --restore-data`. This explicitly returns the **visible state** to the backup timestamp. The updater restores into a new named volume and prints the volume retaining all newer writes. Preserving that volume permits separate recovery of later activity. Manually starting Compose after this operation requires the selected volume from `~/.local/share/ge-advisor/releases/volume`. The updater always picks it up on its own.

Run `~/.local/bin/ge-advisor-update resume` when both services are healthy and the intended revision is on main. It retries the current head. Manual invocations should use the same environment as the unit if its settings were customized. `previous.json` inside the private release directory records the previous image, volume and backup path. The latest three complete predeployment backups are retained; the updater never removes data volumes. Existing backups elsewhere are unaffected. If a feed outage holds `/healthz` at HTTP 503, investigate the feed and inspect both local services before resuming.
