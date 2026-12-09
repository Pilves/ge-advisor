// "Connect this browser" (web/connect.py). On the PC that runs RuneLite, reads GE Bridge's files from
// a folder the user picked (read-only) and posts them to the app's integration endpoints, as
// scripts/fu_bridge.py does over SSH: state.json as a slot snapshot, new events.jsonl lines as event
// batches against the server's cursor. Only whitelisted numeric and enum fields leave the PC, plus
// carried items' game names (the server needs them to recognise a noted stack). account.json and
// advice.json are never opened, state.json's account name and hash are never copied, and the account
// folder's name is never sent or shown in full.

const LIVE = 'events.jsonl';
const STATE = 'state.json';
const ARCHIVE = /^events-\d{8}T\d{6}\.jsonl$/; // the plugin's EventLog.archiveName: sorts by time
const CURSOR = '/integration/ge-bridge-events/cursor';
export const MAX_READ = 524288; // bytes per batch, as the collector
// tickMs: how often the files are checked (a stat of two files); beatMs: an event batch is posted
// at least this often, so the server knows the log is complete up to now (covered_to).
export const timing = { tickMs: 2000, beatMs: 60000, maxBackoffMs: 60000 };

// --- pure: data in, data out --------------------------------------------------------------------

// PowerShell's [long] / [int] of a JSON value as the collector applies them: missing is 0, and
// anything but an integer in range is refused (the collector would coerce or throw).
function long(value) {
  if (value === undefined || value === null) return 0;
  if (!Number.isSafeInteger(value)) throw new Error('not an integer');
  return value;
}
function int(value) {
  const n = long(value);
  if (n < -2147483648 || n > 2147483647) throw new Error('not a 32-bit integer');
  return n;
}
function items(list) {
  if (!Array.isArray(list)) throw new Error('not a list');
  return list.map((item) => ({ id: int(item?.id), quantity: long(item?.quantity) }));
}
function isoMs(text) {
  // GE Bridge writes Java's Instant.toString(): whole seconds or milliseconds, in UTC.
  const iso = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,9})?Z$/;
  const ms = iso.test(text) ? Date.parse(text.replace(/(\.\d{3})\d+Z$/, '$1Z')) : NaN;
  if (!Number.isSafeInteger(ms)) throw new Error('not a time');
  return ms;
}

const OFFER_TYPES = new Set(['baseline', 'placed', 'fill', 'cancelled', 'completed', 'collected', 'cleared']);

// One events.jsonl line reduced to the whitelisted fields of its type (fu_bridge's Select-Fields):
// null for a type the server does not take (history rows), an exception for an unreadable one.
export function selectFields(ev) {
  if (ev === null || typeof ev !== 'object' || Array.isArray(ev)) return null;
  const type = ev.type == null ? '' : String(ev.type);
  const out = { t: long(ev.t), type };
  if (type === 'start' || type === 'login' || type === 'logout') return out;
  if (type === 'decant') {
    out.doses = long(ev.doses);
    out.from = items(ev.from);
    out.to = items(ev.to);
    return out;
  }
  if (!OFFER_TYPES.has(type)) return null;
  const side = String(ev.side ?? '');
  const state = String(ev.state ?? '');
  if (side !== 'buy' && side !== 'sell') throw new Error('unexpected side');
  if (!/^[A-Z_]{1,20}$/.test(state)) throw new Error('unexpected state');
  Object.assign(out, { slot: int(ev.slot), itemId: int(ev.itemId), side, state });
  for (const k of ['price', 'total', 'done', 'spent']) out[k] = long(ev[k]);
  if (type === 'fill') Object.assign(out, { qty: long(ev.qty), gp: long(ev.gp) });
  if (type === 'collected') {
    for (const k of ['qty', 'coins', 'collectedQty', 'collectedCoins']) out[k] = long(ev[k]);
    out.items = items(ev.items);
  }
  if (ev.offline != null) out.offline = Boolean(ev.offline);
  if (ev.since != null) out.since = isoMs(ev.since);
  if (ev.unobserved != null) out.unobserved = Boolean(ev.unobserved);
  return out;
}

export function parseLines(text) {
  const events = [];
  let skipped = 0;
  for (const line of text.split('\n')) {
    if (line.trim() === '') continue;
    try {
      const event = selectFields(JSON.parse(line));
      if (event) events.push(event);
    } catch {
      skipped++;
    }
  }
  return { events, skipped };
}

// The batch the server stores from `chunk`, the bytes read at `start` of a log of `size` bytes:
// its whole lines, up to `to`. The caller adds the anchor (the hash of the bytes before `to`). An
// archive read to its end is done even if its last line was never finished.
export function sliceBatch(chunk, start, size, live, readAt) {
  const whole = chunk.lastIndexOf(10) + 1;
  const { events, skipped } = parseLines(new TextDecoder().decode(chunk.subarray(0, whole)));
  const reached = start + chunk.length >= size;
  const to = !live && reached ? size : start + whole;
  return { from: start, to, anchor: '', eof: live && to >= size, read_at: readAt, skipped, events };
}

// state.json as /integration/ge-bridge takes it (fu_bridge's Read-Ge): slots, cash, carried items.
export function snapshotPayload(state) {
  if (state?.schema !== 1) throw new Error('unsupported state.json schema');
  const slots = Object.entries(state.grandExchange?.offers ?? {}).map(([key, o]) => {
    if (!/^\d+$/.test(key)) throw new Error('unexpected slot');
    const state = String(o?.state ?? '');
    if (!/^[A-Z_]{1,20}$/.test(state)) throw new Error('unexpected slot state');
    const slot = {
      slot: int(Number(key)),
      state,
      item_id: int(o?.itemId),
      price: long(o?.listedPrice),
      qty: int(o?.totalQuantity),
      filled: int(o?.completedQuantity),
      spent: long(o?.spent),
      seen: Boolean(o?.seenThisSession),
    };
    if (o?.collectedQuantity != null && o.collectedCoins != null) {
      slot.collected_qty = int(o.collectedQuantity);
      slot.collected_gp = long(o.collectedCoins);
    }
    return slot;
  });
  const cash = (container) => {
    let total = 0;
    for (const item of Object.values(container?.items ?? {})) {
      if (item?.id === 995) total += long(item.quantity);
      if (item?.id === 13204) total += long(item.quantity) * 1000; // platinum tokens
    }
    return total;
  };
  const out = {
    saved_at: Math.floor(long(state.timestamp) / 1000),
    logged_in: Boolean(state.loggedIn),
    bank_seen: Math.floor(long(state.bankLastSeenTimestamp) / 1000),
    bank_loaded: Boolean(state.bankLoaded),
    inventory_loaded: Boolean(state.inventoryLoaded),
    ge_loaded: Boolean(state.grandExchange?.loaded),
    bank_cash: cash(state.bank),
    inventory_cash: cash(state.inventory),
    slots,
  };
  if (state.inventoryLoaded && state.inventory?.items != null) {
    // Carried items, coins excluded, quantities summed per item id, by id; the game's item name
    // lets the server count a noted stack (the item's id + 1) as its item.
    const held = new Map();
    const names = new Map();
    for (const item of Object.values(state.inventory.items)) {
      const id = int(item?.id);
      const qty = long(item?.quantity);
      if (id <= 0 || qty <= 0 || id === 995 || id === 13204) continue;
      held.set(id, (held.get(id) ?? 0) + qty);
      const name = item.name == null ? '' : String(item.name);
      if (name.length > 100) throw new Error('unexpected item name'); // the server's limit
      names.set(id, name);
    }
    out.inventory = [...held]
      .sort((a, b) => a[0] - b[0])
      .slice(0, 28)
      .map(([id, qty]) => ({ item_id: id, qty, name: names.get(id) }));
  }
  if (state.bankLoaded && state.bank?.items != null) {
    // Banked items, coins excluded, summed per id: banked units are not "gone", and the Bank
    // panel lists them. Placeholders (quantity 0) are left out. An unreadable bank is skipped,
    // never holding back the slots and carried items above.
    try {
      const banked = new Map();
      for (const item of Object.values(state.bank.items)) {
        const id = int(item?.id);
        const qty = long(item?.quantity);
        if (id <= 0 || qty <= 0 || id === 995 || id === 13204) continue;
        banked.set(id, (banked.get(id) ?? 0) + qty);
      }
      out.bank = [...banked]
        .sort((a, b) => a[0] - b[0])
        .slice(0, 2000) // the server's limit
        .map(([id, qty]) => ({ item_id: id, qty }));
    } catch {
      // out.bank stays unset
    }
  }
  return out;
}

export function validCursor(c) {
  if (!c || !Number.isSafeInteger(c.offset) || c.offset < 0 || typeof c.anchor !== 'string') return null;
  const ok = c.offset ? /^[0-9a-f]{64}$/.test(c.anchor) : c.anchor === '';
  return ok ? { offset: c.offset, anchor: c.anchor } : null;
}

// --- files ---------------------------------------------------------------------------------------

async function hex(buffer) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}
// The cursor's anchor: a hash of the (up to) 256 bytes before `at`.
async function anchorAt(file, at) {
  return at > 0 ? hex(await file.slice(Math.max(0, at - 256), at).arrayBuffer()) : '';
}
async function fileIn(dir, name) {
  try {
    return await (await dir.getFileHandle(name)).getFile();
  } catch (e) {
    if (e.name === 'NotFoundError' || e.name === 'TypeMismatchError') return null;
    throw e;
  }
}
// The live log and the plugin's archives beside it, as file snapshots. No other file is opened.
async function logFiles(dir) {
  // Snapshot live first. If it rotates during this scan, either this snapshot is still
  // readable or a retry uses an archive listing made after its replacement was captured.
  const live = await fileIn(dir, LIVE);
  const others = [];
  for await (const [name, handle] of dir.entries()) {
    if (handle.kind !== 'file' || !ARCHIVE.test(name)) continue;
    const file = await handle.getFile();
    if (file.size > 0) others.push(file);
  }
  return { live, others: others.sort((a, b) => b.lastModified - a.lastModified) };
}
async function fits(file, cursor) {
  return file.size >= cursor.offset && (await anchorAt(file, cursor.offset)) === cursor.anchor;
}

// Account folders under the picked one (one per account that has logged in on this PC), or the
// picked folder itself when it is one. Each: its handle and the size of its event log.
async function accountsIn(root) {
  if (await fileIn(root, STATE)) return [{ dir: root, log: (await fileIn(root, LIVE))?.size ?? 0 }];
  const found = [];
  for await (const handle of root.values()) {
    if (handle.kind === 'directory' && (await fileIn(handle, STATE))) {
      found.push({ dir: handle, log: (await fileIn(handle, LIVE))?.size ?? 0 });
    }
  }
  return found;
}
// The collector follows the account with the longest event log; so does the default here.
export function defaultAccount(accounts) {
  return accounts.reduce((best, a, i) => (a.log > accounts[best].log ? i : best), 0);
}

// Where the cursor continues (fu_bridge's Find-Start): the live log or the archive whose bytes
// still fit it; from an archive's end, the next archive or the live log; else the live log from 0.
async function findStart(cursor) {
  const { live, others } = await logFiles(conn.account);
  if (cursor.offset > 0) {
    for (const file of [live, ...others].filter(Boolean)) {
      if (!(await fits(file, cursor))) continue;
      if (file === live || cursor.offset < file.size) return plan(file, cursor.offset, live, others);
      const later = others.filter((f) => f.name > file.name);
      const next = later.sort((a, b) => (a.name < b.name ? -1 : 1))[0] ?? live;
      return next && plan(next, 0, live, others);
    }
    if (await anotherAccountFits(cursor)) throw stopping('The app follows another account on this PC');
  }
  return live && plan(live, 0, live, others);
}
function plan(file, start, live, others) {
  const after = file === live ? [] : [live, ...others.filter((f) => f.name > file.name)];
  return { file, start, live: file === live, later: after.reduce((n, f) => n + (f?.size ?? 0), 0) };
}
async function anotherAccountFits(cursor) {
  if (conn.root === conn.account) return false;
  for await (const handle of conn.root.values()) {
    if (handle.kind !== 'directory' || (await handle.isSameEntry(conn.account))) continue;
    const { live, others } = await logFiles(handle);
    for (const file of [live, ...others].filter(Boolean)) if (await fits(file, cursor)) return true;
  }
  return false;
}

// --- the loop ------------------------------------------------------------------------------------

export const status = { phase: 'idle', read: null, sent: null, behind: null, error: null, accounts: [] };
const conn = { root: null, account: null, timer: null, busy: false, failures: 0, retryAt: 0 };
// server: the app's cursor in the live log after this tab's last batch (null: in an archive);
// carry: unsent bytes of logs archived since then.
const seen = { events: null, eventsAt: 0, state: null, server: null, size: 0, carry: 0 };

function stopping(text) {
  return Object.assign(new Error(text), { stop: true });
}

async function call(path, body) {
  if (status.phase !== 'running') throw new DOMException('Stopped', 'AbortError');
  let response;
  try {
    response = await fetch(path, {
      signal: conn.abort?.signal,
      method: body ? 'POST' : 'GET',
      headers: { 'HX-Request': 'true', ...(conn.publicDigest && { 'X-GE-Folder': conn.publicDigest }),
                 ...(conn.reader && { 'X-GE-Reader': conn.reader }),
                 ...(body && { 'Content-Type': 'application/json' }) },
      body: body && JSON.stringify(body),
      cache: 'no-store',
    });
  } catch {
    throw new Error('App unreachable');
  }
  if (!response.ok) {
    // A full store explains itself; other failures keep the bare status.
    const detail = response.status === 507 && (await response.json().catch(() => ({}))).detail;
    const text = typeof detail === 'string' ? detail : `App answered ${response.status}`;
    throw Object.assign(new Error(text), { status: response.status });
  }
  return response.json();
}

// Post one batch from the server's cursor. Yield to the next snapshot between batches.
async function sendEvents(at, cursor, readAt) {
  const end = at.start + Math.max(0, Math.min(at.file.size - at.start, MAX_READ));
  const chunk = new Uint8Array(await at.file.slice(at.start, end).arrayBuffer());
  const batch = sliceBatch(chunk, at.start, at.file.size, at.live, readAt);
  batch.anchor = await anchorAt(at.file, batch.to);
  const answer = await call('/integration/ge-bridge-events', { ...batch, base: cursor });
  status.sent = Date.now();
  // An empty successor keeps the last archive cursor. A competing reader can also win the
  // post with a different file at the same offset. Neither ack measures this live file.
  const accepted = answer.offset === batch.to &&
    (answer.anchor === undefined || answer.anchor === batch.anchor);
  seen.server = at.live && accepted ? answer.offset : null;
  seen.carry = 0;
  status.behind = at.file.size - batch.to + at.later;
  return batch.to === batch.from || (at.live && end - at.start < MAX_READ);
}

async function sendSnapshot(file) {
  let payload;
  try {
    const state = JSON.parse(await file.text());
    if (conn.publicDigest) {
      const {stateDigest} = await import('./account-access.js');
      if (await stateDigest(state) !== conn.publicDigest) throw stopping('The selected folder now belongs to a different account.');
    }
    payload = snapshotPayload(state);
  } catch (e) {
    if (conn.publicDigest || e.name === 'NotReadableError' || e.name === 'NotFoundError') throw e;
    status.error = { text: `state.json not read: ${e.message}`, at: Date.now() };
    return;
  }
  // On a tab handoff the last accepted payload may still be on disk. Compare the actual
  // payload and account, so a new save with identical size or mtime still gets a first upload.
  let fingerprint;
  if (conn.publicDigest) {
    fingerprint = await hex(new TextEncoder().encode(conn.publicDigest + JSON.stringify(payload)));
    if (fingerprint === conn.accepted) return;
  }
  try {
    await call('/integration/ge-bridge', payload);
    status.sent = Date.now();
    if (fingerprint) {
      conn.accepted = fingerprint;
      // The upload succeeded even if browser storage has just become unavailable.
      await store('readwrite', s => s.put(fingerprint, 'accepted')).catch(() => {});
    }
  } catch (e) {
    // An older or same-second snapshot (the other collector was first): the next write replaces it.
    if (e.status !== 422) throw e;
    status.error = { text: 'App refused a snapshot (422)', at: Date.now() };
  }
}

async function tick() {
  if (conn.busy || status.phase !== 'running') return;
  conn.busy = true;
  try {
    if (Date.now() >= conn.retryAt) {
      for (let attempt = 0; ; attempt++) {
        try {
          await check();
          break;
        } catch (e) {
          // A file the plugin rewrote or archived while it was being read: read again at once.
          if (!['NotReadableError', 'NotFoundError'].includes(e.name) || attempt >= 2) throw e;
        }
      }
      conn.failures = 0;
    }
  } catch (e) {
    if (conn.abort?.signal.aborted) return;
    if (e.name === 'NotAllowedError' || e.name === 'SecurityError') {
      status.phase = 'lapsed';
    } else if (e.stop || (conn.publicDigest && [401, 403].includes(e.status))) {
      status.phase = 'stopped';
      status.error = { text: e.message, at: Date.now() };
    } else {
      conn.failures++;
      conn.retryAt = Date.now() + Math.min(timing.maxBackoffMs, timing.tickMs * 2 ** conn.failures);
      const text = e.name === 'NotFoundError' ? 'GE Bridge folder or log not found' : e.message || e.name;
      status.error = { text, at: Date.now() };
    }
  } finally {
    conn.busy = false;
    if (status.phase === 'stopped' || status.phase === 'lapsed') lease?.abort();
    render();
    if (fileChanged && status.phase === 'running' && Date.now() >= conn.retryAt) {
      fileChanged = false;
      queueMicrotask(tick);
    } else {
      schedule();
    }
  }
}

async function check() {
  const live = await fileIn(conn.account, LIVE);
  status.read = Date.now();
  if (live && seen.server !== null) {
    if (live.size < seen.size) {
      // Archived since the last check: its unsent rest is still behind.
      seen.carry += Math.max(0, seen.size - seen.server);
      seen.server = 0;
    }
    status.behind = seen.carry + live.size - seen.server;
  }
  seen.size = live?.size ?? 0;
  const events = live ? `${live.size}/${live.lastModified}` : '';
  const eventsDue = events !== seen.events || Date.now() - seen.eventsAt >= timing.beatMs;
  let cursor, at, readAt;
  if (eventsDue) {
    // Verify the chosen account against the server cursor before posting anything for it.
    cursor = validCursor(await call(CURSOR));
    if (!cursor) throw new Error('App sent an unreadable cursor');
    readAt = Date.now();
    at = await findStart(cursor);
  }
  const state = await fileIn(conn.account, STATE);
  const snapshot = state && `${state.size}/${state.lastModified}`;
  if (snapshot && snapshot !== seen.state) {
    await sendSnapshot(state);
    seen.state = snapshot;
  }
  if (eventsDue) {
    if (!at || await sendEvents(at, cursor, readAt)) {
      seen.events = events;
      seen.eventsAt = Date.now();
    } else {
      fileChanged = true; // Continue from the acknowledged cursor immediately after this turn.
    }
  }
}

function schedule() {
  clearTimeout(conn.timer);
  if (status.phase !== 'running') return;
  conn.timer = setTimeout(tick, Math.max(timing.tickMs, conn.retryAt - Date.now()));
}

let fileObserver = null;
let fileChanged = false;

function stopWatching() {
  fileObserver?.disconnect();
  fileObserver = null;
  fileChanged = false;
}

function watchFiles() {
  stopWatching();
  if (!globalThis.FileSystemObserver) return;
  const observer = new FileSystemObserver(() => {
    if (fileObserver !== observer || status.phase !== 'running') return;
    if (conn.busy) fileChanged = true;
    else tick();
  });
  fileObserver = observer;
  // Some versions support only origin-private files. Keep polling if the selected local
  // directory cannot be observed and after missed or coalesced change notifications.
  observer.observe(conn.account).catch(() => observer.disconnect());
}

function start() {
  Object.assign(seen, { events: null, eventsAt: 0, state: null, server: null, size: 0, carry: 0 });
  Object.assign(conn, { failures: 0, retryAt: 0 });
  conn.abort = new AbortController();
  status.phase = 'running';
  watchFiles();
  tick();
}

// --- folder and permission -----------------------------------------------------------------------

function store(mode, act) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('ge-advisor-connect', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('folder');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const tx = open.result.transaction('folder', mode);
      const request = act(tx.objectStore('folder'));
      tx.oncomplete = () => {
        open.result.close();
        resolve(request.result);
      };
      tx.onerror = () => reject(tx.error);
    };
  });
}

// This browser's name for its place in its own PC's event log. Every PC that runs RuneLite keeps
// its own events.jsonl, so each browser keeps its own position on the server (ge_events._position)
// and moving between PCs does not send either log again. Kept when the folder is disconnected.
async function readerName() {
  const saved = await store('readonly', s => s.get('reader'));
  if (typeof saved === 'string' && /^[0-9a-f]{32}$/.test(saved)) return saved;
  const name = Array.from(crypto.getRandomValues(new Uint8Array(16)),
                          b => b.toString(16).padStart(2, '0')).join('');
  await store('readwrite', s => s.put(name, 'reader'));
  return name;
}

const publicPage = () => $('connect')?.dataset?.publicAccount === '1' || Boolean($('ge-dashboard-sync')?.id);
let channel, lease, owner;
let choice = 0;
let startupFailures = 0;

function halt() {
  stopWatching();
  clearTimeout(conn.timer);
  conn.abort?.abort();
  status.phase = 'idle';
  lease?.abort();
}

function failed(error) {
  status.phase = 'stopped';
  status.error = { text: error.message || error.name, at: Date.now() };
  render();
}

async function select(root, account) {
  const accounts = await accountsIn(root);
  if (!accounts.length) throw new Error('No GE Bridge account folder there');
  const selected = account ? null : accounts[defaultAccount(accounts)];
  let dir = selected?.dir;
  for (const a of accounts) if (account && (await a.dir.isSameEntry(account))) dir = a.dir;
  if (!dir) throw new Error('The previously selected GE Bridge account folder is missing');
  return {root, account: dir, accounts};
}

async function checkedDigest(account, signal) {
  const {folderDigest, accountRequest} = await import('./account-access.js');
  const digest = await folderDigest(account);
  await accountRequest('check', {digest}, signal);
  return digest;
}

// Connect and Flip share one reader. A queued tab reopens the saved handle only after its
// predecessor releases the origin's lock. Closing the last tab ends collection.
function followSaved(announce = true) {
  halt();
  status.phase = 'standby';
  render();
  const task = new AbortController();
  lease = task;
  const untilReleased = new Promise(resolve => task.signal.addEventListener('abort', resolve, {once:true}));
  navigator.locks.request('ge-advisor-folder-reader', {signal: task.signal}, async () => {
    if (task.signal.aborted) return;
    owner = task;
    if (document.hidden) channel.postMessage('hidden-owner');
    try {
      const saved = await store('readonly', s => s.get('folder'));
      if (task.signal.aborted) return;
      if (!saved) {
        Object.assign(conn, {root: null, account: null, publicDigest: null});
        Object.assign(status, {phase: 'idle', accounts: [], sent: null, read: null, behind: null, error: null});
        return;
      }
      Object.assign(conn, {root: saved.root, account: saved.account});
      if (await saved.root.queryPermission({mode:'read'}) !== 'granted') {
        if (!task.signal.aborted) status.phase = 'lapsed';
        return;
      }
      // Flip uses exactly the previously selected account. Other local accounts only need
      // listing for Connect's explicit selector.
      const chosen = $('connect') ? await select(saved.root, saved.account) : saved;
      const digest = await checkedDigest(chosen.account, task.signal);
      const accepted = await store('readonly', s => s.get('accepted'));
      conn.reader ??= await readerName();
      if (task.signal.aborted) return;
      startupFailures = 0;
      conn.accepted = accepted;
      status.error = null;
      status.accounts = chosen.accounts ?? [];
      conn.publicDigest = digest;
      start();
      await untilReleased;
    } catch (error) {
      if (task.signal.aborted) return;
      if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
        status.phase = 'lapsed';
      } else if (error.stop || [401, 403].includes(error.status)) {
        failed(error);
      } else {
        // The app or the plugin file may be temporarily unavailable during navigation.
        status.phase = 'retrying';
        status.error = {text: error.message, at: Date.now()};
        const delay = Math.min(timing.maxBackoffMs, timing.tickMs * 2 ** startupFailures++);
        conn.timer = setTimeout(() => followSaved(), delay);
      }
    } finally {
      // An aborted HTTP request or disk read can still be unwinding in this tab.
      while (conn.busy) await new Promise(resolve => setTimeout(resolve, 10));
      stopWatching();
      if (owner === task) owner = null;
      render();
    }
  }).catch(error => { if (!task.signal.aborted) failed(error); });
  if (announce && !document.hidden) channel.postMessage('foreground');
}

// After an explicit picker, selector or permission grant. Automatic resume never writes the
// handle back: a disconnect in another tab must also cancel queued readers.
async function use(root, account) {
  const id = ++choice;
  halt();
  while (conn.busy) await new Promise(resolve => setTimeout(resolve, 10));
  try {
    const chosen = await select(root, account);
    if (publicPage()) await checkedDigest(chosen.account);
    if (id !== choice) return;
    await store('readwrite', s => s.put({root, account: chosen.account}, 'folder'));
    conn.reader ??= await readerName();
    if (id !== choice) return;
    Object.assign(conn, {root, account: chosen.account});
    status.accounts = chosen.accounts;
    if (publicPage()) {
      channel.postMessage('changed');
      followSaved();
    } else {
      start();
    }
  } catch (error) { if (id === choice) failed(error); }
}

export async function connect(root) {
  status.error = null;
  await use(root, null);
}

export async function disconnect() {
  ++choice;
  halt();
  await store('readwrite', s => {
    s.delete('accepted');
    return s.delete('folder');
  });
  channel?.postMessage('changed');
  Object.assign(status, { phase: 'idle', read: null, sent: null, behind: null, error: null, accounts: [] });
  render();
}

async function resume() {
  const saved = await store('readonly', s => s.get('folder'));
  if (!saved) return render();
  if ((await saved.root.queryPermission({ mode: 'read' })) === 'granted') return use(saved.root, saved.account);
  Object.assign(conn, { root: saved.root, account: saved.account });
  status.phase = 'lapsed';
  render();
}

async function requestFolderAccess() {
  const {root, account} = conn;
  const id = choice;
  try {
    const permission = await root.requestPermission({mode: 'read'});
    if (id !== choice) return;
    if (permission === 'granted') {
      status.error = null;
      if (publicPage()) return followSaved();
      return use(root, account);
    }
  } catch (error) {
    if (id !== choice) return;
    status.error = {text: error.message || 'Folder access failed', at: Date.now()};
    render();
    return;
  }
  status.error = {text: 'Folder access was declined', at: Date.now()};
  render();
}

// --- page ------------------------------------------------------------------------------------------

const $ = (id) => document.getElementById(id);

function ago(ms) {
  if (ms === null) return '–';
  const s = Math.max(0, Math.round((Date.now() - ms) / 1000));
  return s < 60 ? `${s} s ago` : s < 3600 ? `${Math.floor(s / 60)} min ago` : `${Math.floor(s / 3600)} h ago`;
}
function bytes(n) {
  if (n === null) return '–';
  if (n === 0) return 'none';
  return n < 1024 * 1024 ? `${Math.ceil(n / 1024)} KB` : `${(n / 1048576).toFixed(1)} MB`;
}

let renderedAccounts;

function render() {
  const p = status.phase;
  const access = $('ge-sync-access');
  if (access) {
    access.hidden = !conn.account || !['lapsed', 'stopped'].includes(p);
    $('ge-sync-resume').hidden = p !== 'lapsed';
    $('ge-sync-message').textContent = p === 'stopped' ? 'GE Bridge sync stopped.' : status.error?.text ?? '';
  }
  if (!$('connect')) return;
  const retrying = p === 'running' && conn.failures > 0;
  $('c-state').textContent = {
    idle: 'Not connected',
    standby: 'Syncing in another tab',
    retrying: 'Retrying connection',
    running: retrying
      ? `Retrying in ${Math.max(1, Math.round((conn.retryAt - Date.now()) / 1000))} s`
      : status.behind ? 'Connected, catching up' : 'Connected',
    lapsed: 'Permission lapsed',
    stopped: 'Stopped',
  }[p];
  $('c-state').className = `v ${p === 'running' && !retrying ? (status.behind ? 'attn' : 'done') : p === 'idle' ? 'ok' : 'bad'}`;
  $('c-read').textContent = ago(status.read);
  $('c-sent').textContent = ago(status.sent);
  $('c-behind').textContent = p === 'running' ? bytes(status.behind) : '–';
  $('c-error').textContent = status.error ? `${status.error.text}, ${ago(status.error.at)}` : 'none';
  $('c-resume').hidden = p !== 'lapsed';
  $('c-stop').hidden = p === 'idle';
  $('c-pick').textContent = p === 'idle' ? 'Choose folder' : 'Choose again';
  const accounts = status.accounts;
  $('c-accounts').hidden = accounts.length < 2;
  if (accounts !== renderedAccounts) {
    $('c-account').replaceChildren(
      ...accounts.map((a, i) => new Option(`…${a.dir.name.slice(-4)}, ${bytes(a.log)} log`, String(i))),
    );
    renderedAccounts = accounts;
  }
  accounts.forEach((a, i) => {
    if (a.dir === conn.account) $('c-account').value = String(i);
  });
}

function init() {
  // The folder picker exists only in Chromium on a desktop, and only on HTTPS or localhost.
  const why = !window.isSecureContext
    ? 'Needs HTTPS: the browser hides the folder picker on a plain-HTTP page.'
    : !('showDirectoryPicker' in window) || navigator.userAgentData?.mobile
      ? 'Needs Chrome or Edge on the PC that runs RuneLite.'
      : null;
  if (why) {
    $('c-unsupported').textContent = why;
    $('c-unsupported').hidden = false;
    return;
  }
  $('c-ui').hidden = false;
  $('c-pick').addEventListener('click', async () => {
    let root;
    try {
      root = await window.showDirectoryPicker({ id: 'ge-bridge', mode: 'read' });
    } catch {
      return; // dismissed
    }
    await connect(root);
  });
  $('c-resume').addEventListener('click', requestFolderAccess);
  $('c-stop').addEventListener('click', disconnect);
  $('c-account').addEventListener('change', () => {
    const chosen = status.accounts[Number($('c-account').value)];
    if (chosen) use(conn.root, chosen.dir);
  });
}

function begin() {
  if (publicPage()) {
    if (!window.isSecureContext || !('showDirectoryPicker' in window) || !navigator.locks) return;
    channel = new BroadcastChannel('ge-advisor-folder');
    channel.onmessage = ({data}) => {
      if (data === 'changed') { ++choice; followSaved(); }
      if (data === 'hidden-owner' && !document.hidden && status.phase === 'standby') channel.postMessage('foreground');
      if (data === 'foreground' && document.hidden && owner && !owner.signal.aborted) followSaved(false);
    };
    addEventListener('pagehide', halt);
    addEventListener('pageshow', event => { if (event.persisted) followSaved(); });
    followSaved();
  } else {
    resume().catch(failed);
  }
  addEventListener('visibilitychange', () => {
    if (!document.hidden) {
      if (status.phase === 'retrying') followSaved();
      else { channel?.postMessage('foreground'); tick(); }
    }
  });
  addEventListener('online', () => {
    conn.retryAt = 0;
    if (status.phase === 'retrying') followSaved(); else tick();
  });
  if ($('connect')) setInterval(() => status.phase !== 'running' || render(), 1000);
}

if ($('connect')) {
  init();
  if (window.isSecureContext && 'showDirectoryPicker' in window && !navigator.userAgentData?.mobile) begin();
} else if ($('ge-dashboard-sync')) {
  $('ge-sync-resume').addEventListener('click', requestFolderAccess);
  begin();
}
