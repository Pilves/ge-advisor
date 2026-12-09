import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';

const code = name => readFile(new URL('../src/ge_advisor/web/static/' + name, import.meta.url), 'utf8');
const moduleURL = source => 'data:text/javascript;base64,' + Buffer.from(source).toString('base64');
const accessURL = moduleURL(await code('account-access.js'));
const reader = (await code('connect.js')).replaceAll("'./account-access.js'", JSON.stringify(accessURL));

async function until(predicate) {
  for (let i = 0; i < 250; i++) {
    if (predicate()) return;
    await sleep(5);
  }
  assert.fail('Timed out waiting for the dashboard reader');
}

async function scenario(t, {stored = true, permission = 'granted', check = 200} = {}) {
  const warning = {hidden: true};
  const resume = {addEventListener(type, callback) { this[type] = callback; }};
  const message = {};
  const nodes = {'ge-dashboard-sync': {id: 'ge-dashboard-sync'}, 'ge-sync-access': warning,
    'ge-sync-resume': resume, 'ge-sync-message': message};
  globalThis.document = {hidden: false, getElementById: id => nodes[id] ?? null};
  globalThis.window = {isSecureContext: true, showDirectoryPicker() { assert.fail('prompted'); }};
  const events = {};
  globalThis.addEventListener = (event, callback) => { events[event] = callback; };
  globalThis.BroadcastChannel = class { postMessage() {} };
  Object.defineProperty(navigator, 'locks', {configurable: true, value: {
    request: (_name, _options, callback) => Promise.resolve().then(callback),
  }});
  // Drive retry and file checks explicitly via online/visibility instead of real wall time.
  t.mock.method(globalThis, 'setTimeout', () => 0);
  const config = {check, permission, state: JSON.stringify({schema: 1, accountHash: '1234', timestamp: 100_000})};
  const dir = {
    queryPermission: () => config.permission,
    requestPermission: () => assert.fail('requested permission on load'),
    entries: () => [],
    getFileHandle(name) {
      if (name !== 'state.json') throw new DOMException('missing', 'NotFoundError');
      return {getFile: () => new File([config.state], name, {lastModified: 0})};
    },
  };
  const values = new Map(stored ? [['folder', {root: dir, account: dir}]] : []);
  globalThis.indexedDB = {open() {
    const db = {close() {}, transaction() {
      const tx = {objectStore: () => ({
        get: key => ({result: values.get(key)}),
        put: (value, key) => { values.set(key, value); return {}; },
      })};
      queueMicrotask(() => tx.oncomplete());
      return tx;
    }};
    const open = {result: db};
    queueMicrotask(() => open.onsuccess());
    return open;
  }};
  const requests = [], uploads = [];
  globalThis.fetch = async (path, options) => {
    requests.push(path);
    const code = path === '/access/check' ? config.check : 200;
    if (path === '/integration/ge-bridge') uploads.push(JSON.parse(options.body).saved_at);
    return {ok: code === 200, status: code, json: () => ({offset: 0, anchor: '', error: 'refused'})};
  };
  const {status} = await import(moduleURL(reader) + '#' + t.name.replaceAll(' ', '-'));
  t.after(() => events.pagehide?.());
  return {config, events, status, warning, resume, message, dir, requests, uploads};
}

test('a paired viewer without a saved directory stays silent', async t => {
  const {status, warning, requests} = await scenario(t, {stored: false});
  await until(() => status.phase === 'idle');
  assert.equal(warning.hidden, true);
  assert.deepEqual(requests, []);
});

test('a lapsed dashboard folder can resume in place after an explicit permission grant', async t => {
  const {config, dir, status, warning, resume, message, requests, uploads} = await scenario(t, {permission: 'prompt'});
  await until(() => status.phase === 'lapsed');
  assert.equal(warning.hidden, false);
  assert.equal(resume.hidden, false);
  assert.deepEqual(requests, []);
  dir.requestPermission = () => 'denied';
  await resume.click();
  assert.match(message.textContent, /declined/);
  assert.deepEqual(requests, []);
  dir.requestPermission = ({mode}) => {
    assert.equal(mode, 'read');
    return config.permission = 'granted';
  };
  await resume.click();
  await until(() => uploads.length === 1);
  assert.equal(requests[0], '/access/check');
  assert.equal(warning.hidden, true);
});

test('a folder belonging to a different public session cannot start collection', async t => {
  const {status, warning, requests} = await scenario(t, {check: 403});
  await until(() => status.phase === 'stopped');
  assert.equal(warning.hidden, false);
  assert.deepEqual(requests, ['/access/check']);
});

test('a temporary outage or half-written save recovers, a different account stops uploads', async t => {
  const {config, status, events, uploads, warning} = await scenario(t, {check: 503});
  await until(() => status.phase === 'retrying');
  assert.deepEqual(uploads, []);
  config.check = 200;
  events.online();
  await until(() => uploads.length === 1 && status.sent);
  await sleep(5);
  config.state = '{';
  events.visibilitychange();
  await until(() => status.error);
  config.state = JSON.stringify({schema: 1, accountHash: '1234', timestamp: 110_000}, null, 2);
  events.online();
  await until(() => uploads.length === 2);
  await sleep(5);
  config.state = JSON.stringify({schema: 1, accountHash: '5678', timestamp: 120_000});
  events.visibilitychange();
  await until(() => status.phase === 'stopped');
  assert.deepEqual(uploads, [100, 110]);
  assert.equal(warning.hidden, false);
});
