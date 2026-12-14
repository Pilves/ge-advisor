// GE Bridge serializes its Java long as a decimal string. Never parse it as a JS Number.
export async function folderDigest(dir) {
  const file = await (await dir.getFileHandle('state.json')).getFile();
  return stateDigest(JSON.parse(await file.text()));
}

export async function stateDigest(state) {
  const value = state?.accountHash;
  if (typeof value !== 'string' || !/^-?(0|[1-9]\d{0,18})$/.test(value) || value === '-1' ||
      BigInt.asIntN(64, BigInt(value)).toString() !== value) {
    throw new Error('Choose a GE Bridge account folder with a valid state.json file.');
  }
  const input = new TextEncoder().encode('ge-advisor/account/v1\0' + value);
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', input)),
                    n => n.toString(16).padStart(2, '0')).join('');
}

export async function accountRequest(action, data = {}, signal) {
  const response = await fetch('/access/' + action, {
    method: 'POST', credentials: 'same-origin', cache: 'no-store', signal,
    headers: {'Content-Type': 'application/json', 'HX-Request': 'true'},
    body: JSON.stringify(data),
  });
  const result = await response.json();
  if (!response.ok) throw Object.assign(new Error(result.error || 'Could not complete the account request.'), {status: response.status});
  return result;
}

async function folders(root) {
  async function hasState(dir) {
    try { await dir.getFileHandle('state.json'); return true; }
    catch (e) { if (e.name === 'NotFoundError') return false; throw e; }
  }
  if (await hasState(root)) return [root];
  const found = [];
  for await (const dir of root.values()) if (dir.kind === 'directory' && await hasState(dir)) found.push(dir);
  if (!found.length) throw new Error('No GE Bridge account found. Enable the plugin and log into RuneLite first.');
  return found;
}

// The Connect page uses this same local handle store to resume reading after navigation.
function remember(root, account) {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('ge-advisor-connect', 1);
    request.onupgradeneeded = () => request.result.createObjectStore('folder');
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result;
      const tx = db.transaction('folder', 'readwrite');
      const store = tx.objectStore('folder');
      if (root) store.put({root, account}, 'folder');
      else { store.delete('folder'); store.delete('accepted'); }
      tx.oncomplete = () => {
        db.close();
        const channel = new BroadcastChannel('ge-advisor-folder');
        channel.postMessage('changed');
        channel.close();
        resolve();
      };
      tx.onerror = tx.onabort = () => { db.close(); reject(tx.error); };
    };
  });
}

// Why a chosen folder holds no GE Bridge account, from the names of its subfolders (read here only).
async function wrongFolder(dir) {
  const names = [];
  for await (const [name, handle] of dir.entries()) if (handle.kind === 'directory') names.push(name);
  if (names.includes('plugin-data')) return 'Almost: open plugin-data, then ge-bridge, and choose that folder.';
  if (names.includes('ge-bridge')) return 'Almost: open ge-bridge and choose that folder.';
  if (dir.name === 'ge-bridge') return 'GE Bridge has not saved anything yet. Log in to the game with the plugin on, then choose the folder again.';
  return 'That is not the GE Bridge folder. Copy the path above, paste it into the picker, then choose again.';
}

// What a player recognises an account by, from its state.json on this PC: the character name GE
// Bridge saves as `rsn`, coins carried, and when the file was saved. Shown on the page only; requests
// carry the digest of accountHash and nothing else from this file.
export function accountSummary(state) {
  const name = typeof state?.rsn === 'string' ? state.rsn.trim().slice(0, 12) : '';
  let coins = 0;
  for (const item of Object.values(state?.inventory?.items ?? {})) {
    if (item?.id === 995) coins += Number(item.quantity) || 0;
    if (item?.id === 13204) coins += (Number(item.quantity) || 0) * 1000; // platinum tokens
  }
  return {name, coins, saved: Number(state?.timestamp) || 0, loggedIn: state?.loggedIn !== false};
}

export function describeAccount(summary, folderName, now) {
  const gp = n => n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : n >= 1e6 ? (n / 1e6).toFixed(2) + 'M'
    : n >= 1e4 ? Math.round(n / 1e3) + 'K' : n.toLocaleString('en-US');
  const s = Math.max(0, Math.round((now - summary.saved) / 1000));
  const ago = !summary.saved ? null : s < 90 ? 'saved just now' : s < 5400 ? `saved ${Math.round(s / 60)} min ago`
    : s < 129600 ? `saved ${Math.round(s / 3600)} h ago` : `saved ${Math.round(s / 86400)} days ago`;
  return {
    title: summary.name || 'Account ending ' + folderName.slice(-4),
    detail: [summary.loggedIn ? 'logged in' : 'logged out', gp(summary.coins) + ' coins carried', ago].filter(Boolean).join(' · '),
  };
}

function keyFile(key) {
  return `GE Advisor recovery key\n\n${key}\n\nTo add a browser, pair it with a code from one that is still signed in (Account, then Create pairing code).\n` +
    `Use this key only if no browser is signed in: open ${location.origin}/access?recover and enter it.\n` +
    'Using it signs out every other browser and replaces this key. Keep it private: it opens your GE Advisor account, not your game account.\n';
}

// The page: one [data-screen] at a time when signed out; the account controls when signed in.
function init() {
  const el = id => document.getElementById(id);
  const screens = [...document.querySelectorAll('[data-screen]')];
  let root, choices, current, shown, moved = false;
  // This PC's folder, when its account turned out to be linked already: kept once paired.
  let linking = null;
  function show(name, note) {
    current = name;
    for (const s of screens) s.hidden = !s.dataset.screen.split(' ').includes(name);
    for (const n of document.querySelectorAll('[data-only]')) n.hidden = n.dataset.only !== name;
    el('redeem-h')?.setAttribute('aria-level', name === 'pair' ? '1' : '2');
    for (const m of document.querySelectorAll('.msg')) m.textContent = '';
    for (const n of document.querySelectorAll('.note')) { n.hidden = true; n.textContent = ''; }
    const box = note && screens.find(s => !s.hidden && s.querySelector('.note'))?.querySelector('.note');
    if (box) { box.textContent = note; box.hidden = false; } else if (note) say(note);
    // Each screen is a step: move focus and the view to its heading, not on first paint.
    if (moved) {
      const heading = screens.find(s => !s.hidden)?.querySelector('h1, h2');
      heading?.setAttribute('tabindex', '-1'); heading?.focus({preventScroll: true});
      scrollTo({top: 0});
    }
    moved = true;
  }
  function say(text) {
    const box = screens.find(s => !s.hidden && s.querySelector('.msg'))?.querySelector('.msg') ?? el('message');
    box.textContent = text;
  }
  const master = new URLSearchParams(location.hash.slice(1)).get('owner');
  if (master && el('owner-claim')) el('owner-claim').value = master;
  if (location.hash) history.replaceState(null, '', location.pathname + location.search);
  function bind(node, event, fn) {
    node?.addEventListener(event, async e => {
      e.preventDefault();
      const button = node.tagName === 'FORM' ? node.querySelector('button') : node;
      button.disabled = true;
      say('');
      try { await fn(e); } catch (err) {
        say(err instanceof SyntaxError || err instanceof TypeError
          ? 'Could not reach GE Advisor. Check your connection and try again.' : err.message);
      } finally { button.disabled = false; }
    });
  }
  function secret(label, value, note, container, kind) {
    const panel = el('secret-panel');
    container?.append(panel);
    panel.hidden = false;
    shown = kind;
    (el('secret-label').querySelector('span') ?? el('secret-label')).textContent = label;
    el('secret').textContent = value; el('secret-copy').dataset.copy = value;
    el('secret-copy').dataset.copyLabel = label;
    el('secret-copy').classList.toggle('code', kind === 'pair');
    delete el('secret-copy').dataset.copied;
    el('secret-note').textContent = note;
    el('key-actions').hidden = kind !== 'recovery';
  }
  // A new recovery key must be kept before moving on: choosing the folder again cannot replace it.
  function holdUntilSaved() {
    el('key-ack').hidden = false;
    el('key-saved').checked = false;
    const gate = () => {
      for (const a of document.querySelectorAll('#continue a, #view-advice a')) {
        if (el('key-saved').checked) a.removeAttribute('aria-disabled'); else a.setAttribute('aria-disabled', 'true');
      }
    };
    el('key-saved').addEventListener('change', gate);
    gate();
  }
  function finish(result, sync) {
    show(sync ? 'done' : 'paired');
    if (result.recovery) {
      secret('Save your recovery key', result.recovery, 'If this browser ever forgets you, after cleared data or on another PC, this key gets you back to your trades; choosing the folder again will not.', null, 'recovery');
      holdUntilSaved();
    }
  }
  function openRecovery() {
    const box = el('recover-box');
    if (!box) return;
    box.open = true;
    box.querySelector('input').focus();
  }
  addEventListener('click', e => { if (e.target.closest('a[aria-disabled="true"]')) e.preventDefault(); });
  el('key-download')?.addEventListener('click', () => {
    const url = URL.createObjectURL(new Blob([keyFile(el('secret').textContent)], {type: 'text/plain'}));
    const a = Object.assign(document.createElement('a'), {href: url, download: 'ge-advisor-recovery-key.txt'});
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  for (const go of document.querySelectorAll('[data-go]')) go.addEventListener('click', e => { e.preventDefault(); show(go.dataset.go); });

  if (el('signup')) {
    // The folder picker exists only in desktop Chrome and Edge, as connect.js also checks.
    const canPick = !!window.showDirectoryPicker && !navigator.userAgentData?.mobile;
    const phone = navigator.userAgentData?.mobile ?? /Android|iPhone|iPad|Mobi/i.test(navigator.userAgent);
    for (const p of document.querySelectorAll('[data-for]')) p.hidden = p.dataset.for !== (phone ? 'phone' : 'desktop');
    const params = new URLSearchParams(location.search);
    show(!canPick ? 'unsupported' : master ? 'folder' : params.has('pair') || params.has('recover') ? 'pair' : 'install');
    if (master && !canPick) say('Open your owner setup link in Chrome or Edge on the PC that runs RuneLite.');
    if (params.has('recover') && !master) openRecovery();
  } else if (master) {
    say('Sign out of this browser, then reopen your original owner setup link.');
  }
  bind(el('choose-folder'), 'click', async () => {
    let selected;
    try { selected = await window.showDirectoryPicker({mode:'read', id:'ge-bridge'}); }
    catch (e) { if (e.name === 'AbortError') return; throw e; }
    let found;
    try { found = await folders(selected); }
    catch (e) { if (e.message.startsWith('No GE Bridge account')) throw new Error(await wrongFolder(selected)); throw e; }
    root = selected; choices = found;
    const now = Date.now();
    const about = await Promise.all(found.map(async dir => {
      try { return accountSummary(JSON.parse(await (await (await dir.getFileHandle('state.json')).getFile()).text())); }
      catch { return accountSummary(null); }
    }));
    // The account saved last is the one most likely being played: offer it first.
    const order = found.map((_, i) => i).sort((a, b) => about[b].saved - about[a].saved);
    el('folder').replaceChildren(...order.map((i, n) => {
      const {title, detail} = describeAccount(about[i], found[i].name, now);
      const option = document.createElement('label');
      option.className = 'acct-opt';
      const radio = Object.assign(document.createElement('input'), {type: 'radio', name: 'account', value: String(i), checked: n === 0});
      const text = document.createElement('span');
      text.append(Object.assign(document.createElement('b'), {textContent: title}), Object.assign(document.createElement('span'), {className: 'detail', textContent: detail}));
      option.append(radio, text);
      return option;
    }));
    el('folder-list').hidden = found.length < 2;
    const one = describeAccount(about[0], found[0].name, now);
    el('found-text').replaceChildren(...(found.length < 2
      ? [Object.assign(document.createElement('b'), {textContent: one.title}), Object.assign(document.createElement('span'), {className: 'detail', textContent: one.detail})]
      : [Object.assign(document.createElement('b'), {textContent: `Found ${found.length} GE Bridge accounts on this PC`}), Object.assign(document.createElement('span'), {className: 'detail', textContent: 'Choose the one you trade on.'})]));
    el('name-note').hidden = !about.some(a => a.name);
    show('found');
  });
  bind(el('link-folder'), 'click', async () => {
    const dir = choices[Number(el('folder').querySelector('input:checked')?.value ?? 0)];
    let digest;
    try { digest = await folderDigest(dir); }
    catch { throw new Error('GE Bridge has not finished saving this account. Log in to the game once, then choose the folder again.'); }
    const data = {digest};
    linking = null;
    if (el('owner-claim').value) data.owner_claim = el('owner-claim').value;
    let result;
    try { result = await accountRequest('connect', data); }
    catch (e) {
      if (e.status === 403 && /already linked/.test(e.message)) {
        linking = {dir, digest};
        show('pair', 'This game account is already connected in another browser. Pair this one: on your phone or another signed-in browser, open Account, click Create pairing code, and enter the code below.');
        return;
      }
      // The service-wide hourly cap on new accounts (accounts.SIGNUPS_PER_HOUR) says only "temporarily".
      if (e.status === 429 && /temporarily unavailable/.test(e.message)) {
        throw new Error('New accounts are paused for now because many joined in the last hour. Try again later.');
      }
      throw e;
    }
    el('owner-claim').value = ''; finish(result, true);
    try { await remember(root, dir); } catch { say('Connected. Choose the folder again on the Connect page.'); }
    try {
      const state = JSON.parse(await (await (await dir.getFileHandle('state.json')).getFile()).text());
      el('game-note').hidden = state.loggedIn !== false;
    } catch {}
  });
  for (const form of document.querySelectorAll('[data-redeem]')) bind(form, 'submit', async () => {
    const result = await accountRequest(form.dataset.redeem, {code: form.elements.code.value.trim()});
    form.reset();
    // Paired from the folder step: read this PC's folder too, if it is this account's.
    if (linking) {
      try {
        await accountRequest('check', {digest: linking.digest});
        await remember(root, linking.dir);
        return finish(result, true);
      } catch {}
    }
    finish(result, false);
  });
  const labels = {pair:'Pairing code',collector:'Collector token',recovery:'New recovery key'};
  const notes = {
    pair: 'Enter it on the other device within five minutes. It works once.',
    collector: 'Store this token privately. It can send trade data for this account.',
    recovery: 'Store this key privately. The previous key no longer works.',
  };
  for (const button of document.querySelectorAll('[data-issue]')) bind(button, 'click', async () => {
    const kind = button.dataset.issue;
    const result = await accountRequest(kind);
    secret(labels[kind], result[kind], notes[kind], button.closest('.panel-body'), kind);
  });
  const deletion = el('delete-account');
  bind(deletion, 'submit', async () => {
    await accountRequest('delete', {confirm: deletion.elements.confirm.value});
    try { await remember(null); } finally { location.replace('/'); }
  });
  for (const button of document.querySelectorAll('[data-action]')) bind(button, 'click', async () => {
    await accountRequest(button.dataset.action);
    if (button.dataset.action === 'logout') { try { await remember(null); } finally { location.replace('/'); } }
    else {
      if (shown === 'collector') { el('secret-panel').hidden = true; el('secret').textContent = ''; }
      say('Collector token revoked.');
    }
  });
}
if (document.getElementById('account-access')) init();
