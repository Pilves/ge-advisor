import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const source = await readFile(new URL('../src/ge_advisor/web/static/connect.js', import.meta.url));
globalThis.document = { getElementById: () => null };
const { connect, disconnect, status, MAX_READ } = await import(
  'data:text/javascript;base64,' + source.toString('base64')
);

function account(files) {
  const handles = new Map(Object.entries(files).map(([name, getFile]) => [
    name, {kind: 'file', getFile},
  ]));
  return {
    kind: 'directory',
    entries: () => handles.entries(),
    getFileHandle(name) {
      if (!handles.has(name)) throw new DOMException('Missing', 'NotFoundError');
      return handles.get(name);
    },
    isSameEntry(other) { return other === this; },
  };
}

// The reader hashes and reads files on worker threads, so on a busy host it can need more than
// a fixed number of event-loop turns. Wait on the clock instead (setTimeout is mocked in tests).
async function until(done, ms = 10000) {
  const deadline = performance.now() + ms;
  while (!done() && performance.now() < deadline) await new Promise(setImmediate);
}

function folder(...accounts) {
  return { getFileHandle() { throw new DOMException('Missing', 'NotFoundError'); },
           values: () => accounts.values() };
}

function database(values = new Map()) {
  return {
    open() {
      const result = {
        close() {},
        transaction() {
          const tx = {objectStore: () => ({
            get: key => ({result: values.get(key)}),
            put(value, key) { values.set(key, value); return {}; },
            delete() { return {}; },
          })};
          queueMicrotask(() => tx.oncomplete());
          return tx;
        },
      };
      const request = {result};
      queueMicrotask(() => request.onsuccess());
      return request;
    },
  };
}
function snapshot(seconds) {
  return new File([JSON.stringify({schema: 1, timestamp: seconds * 1000})], 'state.json',
                  {lastModified: seconds * 1000});
}

const initial = '{"t":1,"type":"login"}\n';
const anchor = createHash('sha256').update(initial).digest('hex');
const archiveName = 'events-20261119T000000.jsonl';

test('a reconnect posts current and newly saved state between ordered history batches', async (t) => {
  t.mock.method(globalThis, 'setTimeout', () => 0);
  const saved = new Map();
  globalThis.indexedDB = database(saved);
  const readers = new Set();
  let state = snapshot(100);
  // Each padded synthetic record occupies half a batch plus one. An archive reader must
  // therefore post twice before it can move to the live log.
  const padding = 'a'.repeat(MAX_READ / 2);
  const record = (time) => JSON.stringify({t: time, type: 'start', padding}) + '\n';
  const archive = new File([initial, record(2), record(3)], archiveName);
  const live = new File(['{"type":"logout","t":4}\n'], 'events.jsonl');
  const dir = account({'state.json': () => state, 'events.jsonl': () => live,
                       [archiveName]: () => archive});
  let cursor = {offset: initial.length, anchor};
  const messages = [];
  const done = Promise.withResolvers();
  globalThis.fetch = async (path, request) => {
    readers.add(request.headers['X-GE-Reader']);
    let result = cursor;
    const body = request.body && JSON.parse(request.body);
    if (path.endsWith('/ge-bridge')) {
      messages.push(['snapshot', body.saved_at]);
      result = {};
    } else if (path.endsWith('/ge-bridge-events')) {
      assert.deepEqual(body.base, cursor);
      messages.push(['events', ...body.events.map(e => e.t)]);
      if (body.events[0]?.t === 2) state = snapshot(110);
      cursor = result = {offset: body.to, anchor: body.anchor};
      if (body.eof) done.resolve();
    }
    return {ok: true, json: () => result};
  };
  await connect(dir);
  await done.promise;
  await disconnect();
  assert.deepEqual(messages, [
    ['snapshot', 100], ['events', 2], ['snapshot', 110], ['events', 3], ['events', 4],
  ]);
  // One name for this browser's place in its PC's log, on every request, kept for next time.
  assert.equal(readers.size, 1);
  assert.match([...readers][0], /^[0-9a-f]{32}$/);
  assert.equal(saved.get('reader'), [...readers][0]);
});

test('a private connection refuses a different account before sending its snapshot', async (t) => {
  t.mock.method(globalThis, 'setTimeout', () => 0);
  globalThis.indexedDB = database();
  const dir = (line) => account({
    'events.jsonl': () => new File([line], 'events.jsonl'),
    'state.json': () => snapshot(100),
  });
  const other = dir(initial);
  const selected = dir('longer unrelated event log which the selector prioritises\n');
  const requests = [];
  globalThis.fetch = async (path) => {
    requests.push(path);
    return {ok: true, json: () => ({offset: initial.length, anchor})};
  };
  await connect(folder(other, selected));
  await until(() => status.phase !== 'running');
  assert.equal(status.phase, 'stopped');
  assert.match(status.error.text, /another account/);
  assert.deepEqual(requests, ['/integration/ge-bridge-events/cursor']);
  await disconnect();
});

test('a full store shows the server\'s reason and keeps retrying', async (t) => {
  t.mock.method(globalThis, 'setTimeout', () => 0);
  globalThis.indexedDB = database();
  const reason = 'This account has reached its storage limit, so new game data is not being saved.';
  globalThis.fetch = async () => ({ok: false, status: 507, json: async () => ({detail: reason})});
  await connect(folder(account({
    'events.jsonl': () => new File([initial], 'events.jsonl'),
    'state.json': () => snapshot(100),
  })));
  await until(() => status.error);
  assert.equal(status.error.text, reason);
  assert.equal(status.phase, 'running');
  await disconnect();
});
