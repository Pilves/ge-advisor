#!/usr/bin/env bash
# Restart a ge-advisor container that Docker reports unhealthy. Compose's restart
# policy reacts only to a process exit, so a hung process otherwise stays hung.
# Before restarting, save thread stacks so the hang can be diagnosed afterwards.
set -uo pipefail

PROJECT=${GE_WATCHDOG_PROJECT:-osrs-flipper}
INCIDENTS=${GE_WATCHDOG_DIR:-$HOME/.local/share/ge-advisor/incidents}
STATE=${XDG_STATE_HOME:-$HOME/.local/state}/ge-advisor-watchdog
# A container still unhealthy this soon after its last restart is not a hang a
# restart fixes; leave it alone rather than loop.
COOLDOWN=${GE_WATCHDOG_COOLDOWN:-900}

# The updater recreates containers during a release and owns them meanwhile.
if [ "$(systemctl --user show -p ActiveState --value ge-advisor-update.service)" = activating ]; then
    exit 0
fi

mkdir -p "$STATE"
now=$(date -u +%s)
docker ps --filter "label=com.docker.compose.project=$PROJECT" --filter health=unhealthy \
    --format '{{.Names}}' | while read -r name; do
    stamp="$STATE/$name"
    if [ -f "$stamp" ] && [ $((now - $(cat "$stamp"))) -lt "$COOLDOWN" ]; then
        echo "$name still unhealthy within ${COOLDOWN}s of its last restart; not restarting"
        continue
    fi
    dir="$INCIDENTS/$name-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$dir"
    docker inspect "$name" >"$dir/inspect.json"
    docker logs --since 30m "$name" >"$dir/container.log" 2>&1
    pid=$(docker inspect -f '{{.State.Pid}}' "$name")
    # sudo: the process runs as another user in its own namespaces, so ptrace and
    # its /proc entries need root. Best effort; the restart happens either way.
    # The redirects below deliberately run as this user, so the evidence is ours.
    # shellcheck disable=SC2024
    if command -v gdb >/dev/null && sudo -n true 2>/dev/null; then
        exe=$(sudo -n readlink "/proc/$pid/exe")
        sudo -n cat "/proc/$pid/maps" >"$dir/maps.txt" 2>&1
        # The shipped binary is stripped: keep raw addresses with the maps above
        # and resolve them later against an unstripped build of the same commit.
        sudo -n timeout 120 gdb -batch -nx -ex 'set pagination off' \
            -ex "set sysroot /proc/$pid/root" -ex "file /proc/$pid/root$exe" \
            -ex "attach $pid" -ex 'thread apply all bt 40' -ex detach \
            >"$dir/stacks.txt" 2>&1
    fi
    echo "$now" >"$stamp"
    echo "$name unhealthy; evidence in $dir; restarting"
    docker restart "$name" >/dev/null
done
