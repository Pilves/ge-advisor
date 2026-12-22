#!/bin/bash
# A verified daily copy of all accounts and the market, taken from the running service's own volume
# by its own image. The updater only copies at a release, so a quiet month would have none.
# Restore: see "Backup" in deploy/UPDATES.md.
set -euo pipefail
umask 077
root=$HOME/.local/share/ge-advisor/backups/daily
keep=3
container=osrs-flipper-ge-advisor-1
image=$(docker inspect -f '{{.Image}}' "$container")
volume=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Name}}{{end}}{{end}}' "$container")
[ -n "$volume" ]
mkdir -p "$root"
mapfile -t paths < <(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$container" | grep -E '^GE_(DB_PATH|ACCOUNTS_DIR)=')
folder=$(mktemp -d "$root/$(date -u +%Y%m%dT%H%M%SZ)-XXXX")
# `backup create` checks the complete set and fails if it doesn't hold.
if ! docker run --pull=never --rm --network=none --user=0 "${paths[@]/#/--env=}" -v "$volume:/data" \
  -v "$folder:/backup" "$image" backup create /backup/set --owner "$(id -u):$(id -g)"; then
  rm -rf -- "$folder"
  exit 1
fi
# Only finished sets count, and only older ones go.
ls -1d "$root"/*/set/backup.json | sort | head -n "-$keep" | while read -r old; do
  rm -rf -- "${old%/set/backup.json}"
done
