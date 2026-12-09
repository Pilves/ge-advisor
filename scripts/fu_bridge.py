"""Read the game PC's GE Bridge, Flipping Utilities and Bank Memory files over SSH and post them
to the app. Only whitelisted numeric and enum fields leave the PC, never the account name.

Two modes share the PowerShell below:
- default (ge-advisor-fu.timer, every minute): one read of everything, then exit. While the
  stream below is up it reads only Flipping Utilities and Bank Memory, every LIGHT_EVERY_MIN
  minutes, so the two never post the same GE Bridge data or fight over the event cursor.
- --follow (ge-advisor-follow.service): one long-lived SSH session whose PowerShell loop sends
  GE Bridge's event log lines and state snapshot as soon as the plugin writes them, plus a
  heartbeat every BEAT_S seconds. It reconnects with backoff and always resumes from the
  server's event cursor.
"""

import base64
import hashlib
import json
import os
import queue
import re
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

# Shared by both modes.
SETUP = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
"""

READ_FU = r"""
$dir = Join-Path $env:USERPROFILE '.runelite\plugin-data\flipping-utilities'
$files = @(Get-ChildItem -LiteralPath $dir -Filter '*.json' | Where-Object {
    $_.Name -notin @('accountwide.json', 'trades.json') -and
    $_.Name -notmatch '(?i)\.(backup|special)\.json$'
})
if ($files.Count -lt 1) { throw 'Missing account file' }
# A second account logged in on this PC adds its own file; follow the one with the trading history.
$file = @($files | Sort-Object Length -Descending)[0]
$data = Get-Content -Raw -Encoding UTF8 -LiteralPath $file.FullName | ConvertFrom-Json
if ($null -eq $data.lastOffers) { throw 'Missing slot snapshot' }
$slots = @($data.lastOffers.PSObject.Properties | ForEach-Object {
    $e = $_.Value
    [ordered]@{ slot = [int]$_.Name; item_id = [int]$e.id; state = [string]$e.st;
                qty = [int]$e.tQIT; filled = [int]$e.cQIT; price = [long]$e.p }
})
$saved = [long]([DateTimeOffset]$file.LastWriteTimeUtc).ToUnixTimeSeconds()
$result = [ordered]@{ saved_at = $saved; slots = $slots }
"""

READ_BANK = r"""
# Bank Memory stores all account names in RuneLite's profiles. Select only an unambiguous
# normal-world bank and transmit only item ids, quantities and its observation time.
try {
    $profiles = Join-Path $env:USERPROFILE '.runelite\profiles2'
    $banks = @()
    foreach ($profile in @(Get-ChildItem -LiteralPath $profiles -File)) {
        $lines = @(Get-Content -LiteralPath $profile.FullName |
            Where-Object { $_ -match '^bankMemory\.currentList=' })
        foreach ($line in $lines) {
            $value = $line.Substring($line.IndexOf('=') + 1)
            $value = $value.Replace('\:', ':').Replace('\#', '#').Replace('\=', '=')
            $banks += @((ConvertFrom-Json -InputObject $value) |
                Where-Object { $_.worldType -eq 'DEFAULT' -or $null -eq $_.worldType })
        }
    }
    if ($banks.Count -eq 1) {
        $bank = $banks[0]
        $when = [DateTime]::ParseExact($bank.dateTimeString, 'HH:mm:ss, d MMM yyyy',
            [Globalization.CultureInfo]::InvariantCulture)
        $when = [DateTime]::SpecifyKind($when, [DateTimeKind]::Local)
        $parts = @($bank.itemData.Split(',') | Where-Object { $_ -ne '' })
        if ($parts.Count % 2 -ne 0) { throw 'Invalid bank items' }
        $items = @()
        for ($i = 0; $i -lt $parts.Count; $i += 2) {
            $items += [ordered]@{ item_id = [int]$parts[$i]; qty = [int]$parts[$i + 1] }
        }
        $result.bank = [ordered]@{
            saved_at = [long]([DateTimeOffset]$when).ToUnixTimeSeconds(); items = $items
        }
    }
} catch { }
"""

GE_FUNCTIONS = r"""
$geRoot = Join-Path $env:USERPROFILE '.runelite\plugin-data\ge-bridge'
# One folder per account that has logged in on this PC. Follow the one with the longest event
# log (the trading account), so a brief login on another account cannot blind the feed.
function Find-Account {
    if ($selectedGeAccount) {
        $chosen = Join-Path $geRoot $selectedGeAccount
        return Get-Item -LiteralPath $chosen -ErrorAction SilentlyContinue
    }
    @(Get-ChildItem -LiteralPath $geRoot -Directory | Where-Object {
        # state.json.tmp: the plugin deletes state.json before renaming its replacement over it.
        (Test-Path -LiteralPath (Join-Path $_.FullName 'state.json')) -or
        (Test-Path -LiteralPath (Join-Path $_.FullName 'state.json.tmp'))
    } | Sort-Object {
        $log = Join-Path $_.FullName 'events.jsonl'
        if (Test-Path -LiteralPath $log) { (Get-Item -LiteralPath $log).Length } else { 0 }
    } -Descending)[0]
}
# Shared with writers and deleters: the plugin appends to events.jsonl and replaces state.json
# (write state.json.tmp, then rename over it) while this reads.
function Open-Shared($path) { [IO.File]::Open($path, 'Open', 'Read', 'ReadWrite, Delete') }
function Cash($container) {
    $total = [long]0
    foreach ($entry in $container.items.PSObject.Properties) {
        if ($entry.Value.id -eq 995) { $total += [long]$entry.Value.quantity }
        if ($entry.Value.id -eq 13204) { $total += [long]$entry.Value.quantity * 1000 }
    }
    return $total
}
# GE Bridge's state: only the fields needed for offers, cash and carried items. The file also
# names the account; that is never read into the result.
function Read-Ge($acct) {
    $fs = Open-Shared (Join-Path $acct.FullName 'state.json')
    try { $text = (New-Object IO.StreamReader($fs, [Text.Encoding]::UTF8)).ReadToEnd() }
    finally { $fs.Dispose() }
    $ge = ConvertFrom-Json $text
    if ($ge.schema -ne 1) { throw 'Unsupported state schema' }
    $slots = @($ge.grandExchange.offers.PSObject.Properties | ForEach-Object {
        $o = $_.Value
        $slot = [ordered]@{ slot = [int]$_.Name; state = [string]$o.state; item_id = [int]$o.itemId;
            price = [long]$o.listedPrice; qty = [int]$o.totalQuantity;
            filled = [int]$o.completedQuantity; spent = [long]$o.spent;
            seen = [bool]$o.seenThisSession }
        if ($null -ne $o.collectedQuantity -and $null -ne $o.collectedCoins) {
            $slot.collected_qty = [long]$o.collectedQuantity
            $slot.collected_gp = [long]$o.collectedCoins
        }
        $slot
    })
    $out = [ordered]@{
        saved_at = [long][Math]::Floor($ge.timestamp / 1000)
        logged_in = [bool]$ge.loggedIn
        bank_seen = [long][Math]::Floor($ge.bankLastSeenTimestamp / 1000)
        bank_loaded = [bool]$ge.bankLoaded
        inventory_loaded = [bool]$ge.inventoryLoaded
        ge_loaded = [bool]$ge.grandExchange.loaded
        bank_cash = Cash $ge.bank
        inventory_cash = Cash $ge.inventory
        slots = $slots
    }
    # Carried items as item ids, summed quantities and the game's item name, coins excluded.
    # The name lets the server recognise a noted stack (the item's id + 1, same name).
    if ($ge.inventoryLoaded -and $null -ne $ge.inventory.items) {
        $held = @{}
        $heldName = @{}
        foreach ($entry in $ge.inventory.items.PSObject.Properties) {
            $id = [int]$entry.Value.id
            $qty = [long]$entry.Value.quantity
            if ($id -le 0 -or $qty -le 0 -or $id -eq 995 -or $id -eq 13204) { continue }
            $held[$id] = [long]$held[$id] + $qty
            $heldName[$id] = [string]$entry.Value.name
        }
        $out.inventory = @($held.GetEnumerator() | Sort-Object Name |
            Select-Object -First 28 |
            ForEach-Object { [ordered]@{ item_id = [int]$_.Name; qty = [long]$_.Value;
                name = $heldName[$_.Name] } })
    }
    return $out
}
"""

LOG_FUNCTIONS = r"""
# GE Bridge's event log (events.jsonl beside state.json): the lines after the server's cursor, at
# most 512 KiB per read, reduced to whitelisted numeric and enum fields (no item names, no
# free-text `history` rows). The cursor is a byte offset and a hash of the 256 bytes before it.
# When the live file no longer has those bytes there, the plugin's archive that does is read on,
# then each later archive and the live file; with none, the live file is read from its start.
# The server ignores repeated lines.
$sha = [Security.Cryptography.SHA256]::Create()
function Read-At($fs, $at, $count) {
    $buf = New-Object byte[] $count
    $fs.Position = $at
    $got = 0
    while ($got -lt $count) {
        $n = $fs.Read($buf, $got, $count - $got)
        if ($n -le 0) { break }
        $got += $n
    }
    if ($got -lt $count) { [Array]::Resize([ref]$buf, $got) }
    return ,$buf
}
function Get-Anchor($fs, $at) {
    if ($at -le 0) { return '' }
    $n = [Math]::Min(256, $at)
    $digest = $sha.ComputeHash((Read-At $fs ($at - $n) $n))
    return -join ($digest | ForEach-Object { $_.ToString('x2') })
}
# Whether the bytes before $at still hash to $anchor: the file is the one the cursor belongs to.
function Test-Anchor($path, $at, $anchor) {
    $fs = Open-Shared $path
    try { return (Get-Anchor $fs $at) -eq $anchor } finally { $fs.Dispose() }
}
# The leading comma keeps a one-element list a list (functions unroll their output).
function Item-List($list) {
    ,@($list | ForEach-Object {
        [ordered]@{ id = [int]$_.id; quantity = [long]$_.quantity }
    })
}
$offerTypes = @('baseline', 'placed', 'fill', 'cancelled', 'completed', 'collected', 'cleared')
function Select-Fields($ev) {
    $type = [string]$ev.type
    $out = [ordered]@{ t = [long]$ev.t; type = $type }
    if ($type -in @('start', 'login', 'logout')) { return $out }
    if ($type -eq 'decant') {
        $out.doses = [long]$ev.doses
        foreach ($k in 'from', 'to') { $out[$k] = Item-List $ev.$k }
        return $out
    }
    if ($type -notin $offerTypes) { return $null }
    if ([string]$ev.side -notin @('buy', 'sell')) { throw 'Unexpected side' }
    if ([string]$ev.state -notmatch '^[A-Z_]{1,20}$') { throw 'Unexpected state' }
    $out.slot = [int]$ev.slot; $out.itemId = [int]$ev.itemId
    $out.side = [string]$ev.side; $out.state = [string]$ev.state
    foreach ($k in 'price', 'total', 'done', 'spent') { $out[$k] = [long]$ev.$k }
    if ($type -eq 'fill') { $out.qty = [long]$ev.qty; $out.gp = [long]$ev.gp }
    if ($type -eq 'collected') {
        foreach ($k in 'qty', 'coins', 'collectedQty', 'collectedCoins') {
            $out[$k] = [long]$ev.$k
        }
        $out.items = Item-List $ev.items
    }
    if ($null -ne $ev.offline) { $out.offline = [bool]$ev.offline }
    if ($null -ne $ev.since) {
        $out.since = [DateTimeOffset]::Parse([string]$ev.since,
            [Globalization.CultureInfo]::InvariantCulture).ToUnixTimeMilliseconds()
    }
    if ($null -ne $ev.unobserved) { $out.unobserved = [bool]$ev.unobserved }
    return $out
}
# The plugin's archives of the log (events-<UTC time>.jsonl, kept beside it), oldest first.
function Get-Archives($live) {
    @(Get-ChildItem -LiteralPath $live.DirectoryName -Filter 'events-*.jsonl' -File |
        Where-Object { $_.Length -gt 0 -and $_.Name -match '^events-\d{8}T\d{6}\.jsonl$' } |
        Sort-Object Name)
}
# What is read after an archive: the next archive, else the live log.
function Next-Log($file, $live) {
    $later = @(Get-Archives $live | Where-Object { $_.Name -gt $file.Name })
    if ($later.Count -gt 0) { return $later[0] }
    return $live
}
# Where reading continues for the cursor: the live log or the archive whose bytes still fit it;
# from an archive's end, the next archive or the live log; else the live log from its start.
function Find-Start($live, $offset, $anchor) {
    $live.Refresh()
    if ($offset -gt 0) {
        # Check live first. A rotation between checking live and enumerating archives is then
        # visible in the archive list, or the matched live handle is rechecked by Read-Batch.
        if ($live.Length -ge $offset -and (Test-Anchor $live.FullName $offset $anchor)) {
            return $live, $offset
        }
        $archives = @(Get-Archives $live)
        [Array]::Reverse($archives)
        foreach ($c in $archives) {
            if ($c.Length -lt $offset) { continue }
            if (-not (Test-Anchor $c.FullName $offset $anchor)) { continue }
            if ($offset -lt $c.Length) { return $c, $offset }
            return (Next-Log $c $live), 0, $c
        }
    }
    return $live, 0
}
# One batch as the server stores it: the whole lines from $start on.
function Read-Batch($src, $start, $isLive, $expectedAnchor, $after) {
    # Taken before reading: everything written before it is in what is read.
    $readAt = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    $fs = Open-Shared $src.FullName
    try {
        # From archive EOF, position zero cannot identify the chosen live file. If the old
        # live became an archive while opening this handle, that archive must be read first.
        if ($isLive -and $after -and (Next-Log $after $src).FullName -ne $src.FullName) {
            return $null
        }
        $size = $fs.Length
        # The plugin may have rotated the file after Find-Start. Check and read the same open
        # handle, so even a replacement at least this long cannot skip its first $start bytes.
        if ($start -gt $size -or ($start -gt 0 -and (Get-Anchor $fs $start) -ne $expectedAnchor)) {
            return $null
        }
        $chunk = Read-At $fs $start ([Math]::Min($size - $start, 524288))
        $whole = [Array]::LastIndexOf($chunk, [byte]10) + 1
        $next = $start + $whole
        # An archive read to its end is done (a last line without a newline was never
        # finished). The cursor stays at its end; the next read moves on to the next log.
        if (-not $isLive -and $start + $chunk.Length -ge $size) { $next = $size }
        $anchor = Get-Anchor $fs $next
    } finally { $fs.Dispose() }
    $events = New-Object Collections.ArrayList
    $skipped = 0
    foreach ($line in [Text.Encoding]::UTF8.GetString($chunk, 0, $whole).Split([char]10)) {
        if ($line.Trim().Length -eq 0) { continue }
        try {
            $fields = Select-Fields (ConvertFrom-Json $line)
            if ($null -ne $fields) { [void]$events.Add($fields) }
        } catch { $skipped++ }
    }
    $eof = $isLive -and $next -ge $size
    return [ordered]@{ from = [long]$start; to = [long]$next; anchor = $anchor; eof = $eof;
        read_at = [long]$readAt; skipped = $skipped; events = $events.ToArray() }
}
"""

ONE_SHOT = r"""
if (__READ_GE__) {
    try {
        $acct = Find-Account
        if ($null -ne $acct) { $result.ge = Read-Ge $acct }
    } catch { }
}
$evOffset = __EVENTS_OFFSET__
$evAnchor = '__EVENTS_ANCHOR__'
if ($null -ne $evOffset) {
    try {
        # Same account as the state above: the folder with the longest event log.
        $acct = Find-Account
        if ($null -eq $acct) { throw 'Missing event log' }
        $live = Get-Item -LiteralPath (Join-Path $acct.FullName 'events.jsonl')
        $src, $start, $after = Find-Start $live $evOffset $evAnchor
        $batch = Read-Batch $src $start ($src.FullName -eq $live.FullName) $evAnchor $after
        if ($null -ne $batch) { $result.events = $batch }
    } catch { }
}
$result | ConvertTo-Json -Compress -Depth 6
"""

# The follow loop prints one JSON line per message: {"kind": ..., "body": ...}. Kinds: events (a
# batch, possibly empty: it also keeps the log known complete), ge (a state snapshot), beat
# (alive), resync (the cursor no longer fits the files: reconnect at once) and error.
FOLLOW = r"""
$evOffset = __EVENTS_OFFSET__
$evAnchor = '__EVENTS_ANCHOR__'
$beatMs = __BEAT_MS__
# A line that cannot be written means the session is gone: end, never loop on a dead pipe.
function Emit($kind, $body) {
    $message = [ordered]@{ kind = $kind; body = $body }
    $line = ConvertTo-Json -Compress -Depth 7 -InputObject $message
    # ASCII only, whatever the console's code page: an item name with other characters would
    # otherwise reach the server as bytes that are not UTF-8. JSON escapes them.
    $line = [regex]::Replace($line, '[^\x00-\x7e]', { '\u{0:x4}' -f [int][char]$args[0].Value })
    try { [Console]::Out.WriteLine($line); [Console]::Out.Flush() } catch { exit 4 }
}
# Writes to a pipe nobody reads pass silently on Windows, and the shell between sshd and this
# script keeps reading it, so a dropped session would leave this loop running for ever. The
# session's sshd is watched instead, and the loop ends with it; without one it does not start.
function Find-Session {
    $id = $PID
    for ($i = 0; $i -lt 3; $i++) {
        $id = (Get-CimInstance Win32_Process -Filter "ProcessId=$id").ParentProcessId
        if ($null -eq $id) { return $null }
        $p = Get-Process -Id $id -ErrorAction SilentlyContinue
        if ($null -eq $p) { return $null }
        if ($p.ProcessName -eq 'sshd') { return $id }
    }
    return $null
}
$session = Find-Session
if ($null -eq $session) { Emit 'error' 'session'; exit 2 }
function Test-Session {
    $p = Get-Process -Id $session -ErrorAction SilentlyContinue
    return $null -ne $p -and $p.ProcessName -eq 'sshd'
}
$acct = Find-Account
if ($null -eq $acct) { Emit 'error' 'missing'; exit 2 }
$live = Get-Item -LiteralPath (Join-Path $acct.FullName 'events.jsonl')
$statePath = Join-Path $acct.FullName 'state.json'
# The loop sleeps until the plugin writes into the folder, or a second at most. Notifications
# only wake it (queued, so one that lands mid-turn wakes the next wait); the files' sizes and
# stamps decide what is read.
$watch = New-Object IO.FileSystemWatcher $acct.FullName
$watch.NotifyFilter = [IO.NotifyFilters]'FileName, LastWrite, Size'
foreach ($e in 'Changed', 'Created', 'Deleted', 'Renamed') {
    [void](Register-ObjectEvent $watch $e)
}
$watch.EnableRaisingEvents = $true
$src, $pos, $after = Find-Start $live $evOffset $evAnchor
$anchor = if ($pos -gt 0) { $evAnchor } else { '' }
$stateSig = ''
$beatAt = 0
$sessionAt = 0
$acctAt = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() + 60000
while ($true) {
    $now = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    if ($now -ge $sessionAt) {
        $sessionAt = $now + 2000
        if (-not (Test-Session)) { exit 5 }
    }
    try {
        $state = [IO.FileInfo]::new($statePath)
        if ($state.Exists) {
            $sig = "$($state.LastWriteTimeUtc.Ticks)/$($state.Length)"
            # Read once per write; a read that loses the race with a replace is retried next turn.
            if ($sig -ne $stateSig) { $ge = Read-Ge $acct; Emit 'ge' $ge; $stateSig = $sig }
        }
    } catch { }  # A state file being replaced must not stop the event log.
    # Resume the archive one batch at a time. Recheck state immediately between batches.
    if ($src.FullName -ne $live.FullName) {
        $batch = Read-Batch $src $pos $false $anchor $after
        if ($null -eq $batch) { Emit 'resync' 'replaced'; exit 3 }
        Emit 'events' $batch
        if ($now -ge $beatAt) { Emit 'beat' $now; $beatAt = $now + $beatMs }
        $pos = $batch.to; $anchor = $batch.anchor
        if ($pos -ge $src.Length) {
            $after = $src; $src = Next-Log $src $live; $pos = 0; $anchor = ''
            if ($src.FullName -eq $live.FullName) { $beatAt = 0 }
        }
        continue
    }
    try {
        $log = [IO.FileInfo]::new($live.FullName)
        if (-not $log.Exists -or $log.Length -lt $pos) { Emit 'resync' 'replaced'; exit 3 }
        $beat = $now -ge $beatAt
        if ($log.Length -gt $pos -or $beat) {
            $batch = Read-Batch $live $pos $true $anchor $after
            if ($null -eq $batch) { Emit 'resync' 'replaced'; exit 3 }
            if ($batch.to -ne $pos -or $batch.skipped -gt 0 -or $beat) {
                Emit 'events' $batch
                $pos = $batch.to; $anchor = $batch.anchor
                if ($pos -gt 0) { $after = $null }
            }
            if ($beat) { Emit 'beat' $now; $beatAt = $now + $beatMs }
        }
        if ($now -ge $acctAt) {
            $acctAt = $now + 60000
            $found = Find-Account
            if ($null -eq $found -or $found.FullName -ne $acct.FullName) {
                Emit 'resync' 'account'; exit 3
            }
        }
    } catch { }
    [void](Wait-Event -Timeout 1)
    Get-Event | Remove-Event
}
"""

BEAT_S = 15  # the follow session's heartbeat; the app judges the stream by it
WATCHDOG_S = 3 * BEAT_S  # silence after which a follow session counts as dead
HEALTHY_S = 60  # a session that lasted this long resets the backoff
BACKOFF_S = (2, 5, 10, 30, 60)
TIMER_S = 60  # deploy/ge-advisor-fu.timer's OnUnitActiveSec
LIGHT_EVERY_MIN = 5  # while the stream is up, the timer reads FU and Bank Memory this often
# Reasons the follow loop may give; anything else from the PC is reported as "error".
REMOTE_REASONS = {"replaced": "event log replaced", "account": "account folder changed"}
REMOTE_ERRORS = {"missing": "no GE Bridge folder", "session": "no SSH session found on bench"}
MOVED = "cursor moved"
# Ends that are the stream working as meant: another reader (the timer, a browser on the PC)
# moved the cursor, the plugin archived its log, or the account changed. The session re-reads
# the app's cursor and goes on without reporting itself down.
RESYNC = {MOVED, REMOTE_REASONS["replaced"], REMOTE_REASONS["account"]}


def _compact(text: str) -> str:
    # Windows caps a command line at 32,767 characters and the script travels as base64 of
    # UTF-16, so indentation, blank lines and comment lines are left out.
    lines = (line.strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line and not line.startswith("#")) + "\n"


def _with_cursor(text: str, cursor: tuple[int, str] | None) -> str:
    offset, anchor = cursor if cursor is not None else ("$null", "")
    return text.replace("__EVENTS_OFFSET__", str(offset)).replace("__EVENTS_ANCHOR__", anchor)


def script(cursor: tuple[int, str] | None, *, read_ge: bool = True) -> str:
    """The timer's one-shot read: GE Bridge's state unless `read_ge` is off, its event log from
    `cursor` (None: skip the log), Flipping Utilities and Bank Memory."""
    text = SETUP + READ_FU + READ_BANK + GE_FUNCTIONS + LOG_FUNCTIONS + ONE_SHOT
    text = text.replace("__READ_GE__", "$true" if read_ge else "$false")
    return _compact(_with_cursor(text, cursor))


def follow_script(cursor: tuple[int, str], folder=None) -> str:
    selected = f"$selectedGeAccount = '{_folder_id(folder)}'\n" if folder is not None else ""
    text = SETUP + selected + GE_FUNCTIONS + LOG_FUNCTIONS + FOLLOW
    return _compact(_with_cursor(text, cursor).replace("__BEAT_MS__", str(BEAT_S * 1000)))


def ssh_command(target: str, text: str, *, keepalive: bool = False) -> list[str]:
    encoded = base64.b64encode(text.encode("utf-16le")).decode("ascii")
    # A long session must notice a dead link (bench asleep, network gone) by itself.
    alive = ["-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3"] if keepalive else []
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        *alive,
        target,
        "powershell",
        "-NoProfile",
        "-EncodedCommand",
        encoded,
    ]


def _folder_id(value):
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"-?(?:0|[1-9][0-9]{0,18})", value)
        or str(int(value)) != value
        or not -(2**63) <= int(value) < 2**63
        or value == "-1"
    ):
        raise ValueError("Expected a signed GE Bridge account folder number")
    return value


class _RejectRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class PublicCollector:
    """One account and HTTPS service for the lifetime of one native collector process."""

    def __init__(self, config_file):
        # O_NONBLOCK avoids waiting on a mistaken pipe before fstat rejects it.
        fd = os.open(config_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as config:
            info = os.fstat(config.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or not 0 < info.st_size <= 4096
            ):
                raise ValueError("Use a private, owner-readable collector configuration file")
            data = json.loads(config.read(4097))
        if not isinstance(data, dict):
            raise ValueError("Invalid public collector configuration")
        origin = data.get("origin")
        if not isinstance(origin, str):
            raise ValueError("Expected an HTTPS origin")
        url = urlsplit(origin)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("Expected an HTTPS origin")
        self.base = "https://" + url.netloc + "/integration"
        self.folder = _folder_id(data.get("folder"))
        self.digest = hashlib.sha256(("ge-advisor/account/v1\0" + self.folder).encode()).hexdigest()
        self._token = data.get("token")
        if not isinstance(self._token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", self._token):
            raise ValueError("Invalid collector token")
        self.opener = urllib.request.build_opener(_RejectRedirect())

    def open(self, req, timeout):
        if req.full_url not in {
            self.base + suffix
            for suffix in (
                "/collector",
                "/ge-bridge-events/cursor",
                "/ge-bridge-events",
                "/ge-bridge",
            )
        }:
            raise ValueError("Unrecognized public collector endpoint")
        req.add_unredirected_header("User-Agent", "GE-Advisor-Collector/1.0")
        req.add_unredirected_header("Authorization", "Bearer " + self._token)
        req.add_unredirected_header("X-GE-Folder", self.digest)
        return self.opener.open(req, timeout=timeout)


def read_cursor(url: str, public=None) -> tuple[tuple[int, str] | None, bool]:
    """Where the server wants the event log read from (None: skip the log, it cannot say) and
    whether the follow stream is up."""
    req = urllib.request.Request(url, headers={"HX-Request": "true"})
    try:
        opener = public.open if public else urllib.request.urlopen
        with opener(req, timeout=5) as response:
            data = json.load(response)
        offset, anchor = data["offset"], data["anchor"]
    except (OSError, ValueError, KeyError, TypeError):
        return None, False
    stream = data.get("stream") is True
    # Both are embedded in the script, so accept only an integer and a hex digest.
    if type(offset) is not int or offset < 0 or not isinstance(anchor, str):
        return None, stream
    if not re.fullmatch(r"[0-9a-f]{64}" if offset else "", anchor):
        return None, stream
    return (offset, anchor), stream


def post(url: str, data: dict, public=None) -> dict:
    """POST JSON to the app; its JSON answer. Raises OSError (HTTPError for a refusal)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "HX-Request": "true"},
    )
    opener = public.open if public else urllib.request.urlopen
    with opener(req, timeout=10) as response:
        if response.status != 200:
            raise RuntimeError("snapshot was not accepted")
        return json.load(response)


def report(
    base: str, mode: str, *, ok: bool, read: bool, error: str | None = None, public=None, **extra
):
    """Tell the app how this collector is doing; never let that stop the collector."""
    every = BEAT_S if mode == "stream" else TIMER_S
    body = {"mode": mode, "ok": ok, "read": read, "error": error, "every": every} | extra
    try:
        post(base + "/collector", body, public)
    except (OSError, ValueError, RuntimeError):
        pass


def main() -> None:
    if "FU_PUBLIC_CONFIG" in os.environ:
        raise ValueError("Use --follow for public collection from one selected GE Bridge folder")
    target = os.environ.get("FU_SSH_TARGET", "bench")
    endpoint = os.environ.get(
        "FU_SNAPSHOT_URL", "http://127.0.0.1:8710/integration/flipping-utilities"
    )
    base = endpoint.rsplit("/", 1)[0]
    cursor, stream = read_cursor(base + "/ge-bridge-events/cursor")
    if stream and int(time.time() // 60) % LIGHT_EVERY_MIN:
        # The stream carries GE Bridge; Flipping Utilities and Bank Memory can wait.
        report(base, "timer", ok=True, read=False)
        return
    try:
        result = subprocess.run(
            ssh_command(target, script(None if stream else cursor, read_ge=not stream)),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=20,
        )
        payload = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        unreachable = isinstance(e, subprocess.CalledProcessError) and e.returncode == 255
        report(base, "timer", ok=False, read=False, error=_ssh_error(e, unreachable))
        raise
    bank = payload.pop("bank", None)
    ge = payload.pop("ge", None)
    events = payload.pop("events", None)
    # The older Flipping Utilities snapshot must not hold back the GE Bridge feeds below.
    try:
        post(endpoint, payload)
        snapshot_sent = True
    except (OSError, ValueError, RuntimeError):
        snapshot_sent = False
    if events is not None and cursor is not None:
        # The cursor this read was planned from: the app moves its cursor only from that one.
        events["base"] = {"offset": cursor[0], "anchor": cursor[1]}
        # The server moves its cursor only with the events it stored; a failed send is re-read.
        try:
            post(base + "/ge-bridge-events", events)
        except (OSError, ValueError, RuntimeError):
            # Snapshots still update; say so, since the event ledger stalls until this succeeds.
            print("Could not send the GE Bridge event log.", file=sys.stderr)
    if ge is not None:
        try:
            post(base + "/ge-bridge", ge)
        except (OSError, ValueError, RuntimeError):
            pass
    if bank is not None:
        # A missing bank integration must never prevent offer snapshots from updating.
        try:
            post(base + "/bank-memory", bank)
        except (OSError, ValueError, RuntimeError):
            pass
    if not snapshot_sent:
        report(base, "timer", ok=False, read=True, error="app did not take the snapshot")
        raise RuntimeError("snapshot was not accepted")
    report(base, "timer", ok=True, read=True)


def _ssh_error(e: BaseException, unreachable: bool) -> str:
    if unreachable:
        return "bench unreachable"
    if isinstance(e, subprocess.TimeoutExpired):
        return "read timed out"
    return "read failed"


# --- follow mode ------------------------------------------------------------------------------


class Session:
    """One follow session: each line the PC prints becomes a post to the app. `send(path, body)`
    posts under /integration and returns the app's JSON answer; `alive()` is called on every
    heartbeat; `cursor` is the app's event cursor (offset, anchor) the session starts from."""

    def __init__(self, send, alive, cursor: tuple[int, str]):
        self.send, self.alive, self.cursor = send, alive, cursor
        self.beats = 0

    def handle(self, line: bytes) -> str | None:
        """None to go on, else why the session has to end."""
        try:
            message = json.loads(line)
            kind, body = message["kind"], message["body"]
        except (ValueError, KeyError, TypeError):
            return "unreadable output"
        if kind == "events":
            if not isinstance(body, dict):
                return "unreadable output"
            # Planned from the cursor this session last left: the app moves its cursor only from
            # that one, so a batch read after another reader moved it is stored but moves nothing.
            body["base"] = {"offset": self.cursor[0], "anchor": self.cursor[1]}
            try:
                answer = self.send("/ge-bridge-events", body)
            except (OSError, ValueError, RuntimeError):
                # The app's cursor stayed where it was; the next session reads from there.
                return "app did not take the event log"
            # An empty successor keeps the durable previous file until it has a whole line.
            position = (
                self.cursor if body["from"] == body["to"] == 0 else (body["to"], body["anchor"])
            )
            if (
                not isinstance(answer, dict)
                or (answer.get("offset"), answer.get("anchor")) != position
            ):
                # Equal byte counts on different log files still need a fresh plan.
                return MOVED
            self.cursor = position
        elif kind == "ge":
            try:
                self.send("/ge-bridge", body)
            except urllib.error.HTTPError as error:
                if error.code != 422:  # reconnect and retry this snapshot after a server error
                    return "app unreachable"
            except (OSError, ValueError, RuntimeError):
                return "app unreachable"
        elif kind == "beat":
            self.beats += 1
            self.alive()
        elif kind == "resync":
            return REMOTE_REASONS.get(body, "resync") if isinstance(body, str) else "resync"
        else:
            return REMOTE_ERRORS.get(body, "error on bench") if isinstance(body, str) else "error"
        return None


def run_session(proc, session: Session, watchdog_s: float) -> str:
    """Feed the session the process's output lines until it ends; why it ended. The process is
    always gone afterwards."""
    lines: queue.Queue = queue.Queue()

    def pump() -> None:
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    try:
        while True:
            try:
                line = lines.get(timeout=watchdog_s)
            except queue.Empty:
                return f"silent for {watchdog_s:.0f} s"
            if line is None:
                return "bench unreachable" if proc.wait() == 255 else "session ended"
            if (reason := session.handle(line)) is not None:
                return reason
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def follow(
    target: str,
    base: str,
    *,
    spawn=subprocess.Popen,
    sleep=time.sleep,
    clock=time.monotonic,
    wall=time.time,
    log=lambda text: print(text, file=sys.stderr, flush=True),
    sessions: int | None = None,
    public=None,
) -> None:
    """Stream GE Bridge until stopped: connect, follow, and on any end other than a resync report
    it down; then back off and reconnect from the app's cursor. `sessions` bounds the attempts
    (tests)."""
    failures = 0
    last = None  # the last thing logged, so a long outage logs once
    while sessions is None or sessions > 0:
        if sessions is not None:
            sessions -= 1
        cursor, _ = read_cursor(base + "/ge-bridge-events/cursor", public)
        lasted = 0.0
        session = None
        if cursor is None:
            reason = "app unreachable"
        else:
            since = int(wall())

            def alive(since=since) -> None:
                nonlocal last
                report(base, "stream", ok=True, read=True, since=since, public=public)
                if last != "connected":
                    log("GE Bridge stream connected.")
                    last = "connected"

            session = Session(lambda path, body: post(base + path, body, public), alive, cursor)
            started = clock()
            proc = spawn(
                ssh_command(
                    target, follow_script(cursor, public.folder if public else None), keepalive=True
                ),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            reason = run_session(proc, session, WATCHDOG_S)
            lasted = clock() - started
        # Sessions that keep ending early back off all the same, so no end can spin on bench.
        failures = 1 if lasted >= HEALTHY_S else failures + 1
        # A resync is quiet once; one right after another means the stream is mostly not
        # carrying the game (another reader keeps winning), so it says so and the timer steps in.
        if reason in RESYNC and failures == 1:
            text = f"GE Bridge stream resynced: {reason}."
        else:
            report(base, "stream", ok=False, read=False, error=reason, public=public)
            text = f"GE Bridge stream down: {reason}."
        if last != text:
            # Never the remote path or the account name: reasons are fixed texts.
            log(text)
            last = text
        sleep(BACKOFF_S[min(failures, len(BACKOFF_S)) - 1])


if __name__ == "__main__":
    if sys.argv[1:] == ["--follow"]:
        try:
            path = os.environ.get("FU_PUBLIC_CONFIG")
            public = PublicCollector(path) if path is not None else None
            follow(
                os.environ.get("FU_SSH_TARGET", "bench"),
                public.base
                if public
                else os.environ.get("FU_APP_URL", "http://127.0.0.1:8710/integration"),
                public=public,
            )
        except KeyboardInterrupt:
            pass
        except (OSError, ValueError):
            raise SystemExit("Could not open the collector configuration or connection.") from None
        sys.exit(0)
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError):
        # Never log the remote filename, account name, or response body.
        raise SystemExit("Could not read or send the Flipping Utilities snapshot.") from None
