import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { setImmediate as settle } from 'node:timers/promises';

function folder(...accounts) {
  return {
    getFileHandle() { throw new DOMException('Missing', 'NotFoundError'); },
    values() { return accounts.values(); },
  };
}

function account(name, size) {
  return {
    name, kind: 'directory',
    isSameEntry(other) { return this === other; },
    getFileHandle() { return { getFile: () => ({ size, lastModified: 0 }) }; },
  };
}

test('Choose again, change account and reconnect follow the displayed folder', async () => {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      options: [],
      replaceChildren(...options) { this.options = options; },
      addEventListener(name, handler) { this[name] = handler; },
    });
    return elements.get(id);
  }
  globalThis.document = { getElementById: element };
  globalThis.Option = class { constructor(text, value) { Object.assign(this, { text, value }); } };
  globalThis.window = { isSecureContext: true, showDirectoryPicker() {} };
  if (!globalThis.navigator) globalThis.navigator = {};
  globalThis.addEventListener = () => {};
  let refreshStatus;
  globalThis.setInterval = (callback) => { refreshStatus = callback; return 0; };
  globalThis.setTimeout = () => 0;
  globalThis.fetch = async () => ({ ok: false, status: 503 });

  let saved;
  const store = {
    get() { return { result: saved }; },
    put(entry) { saved = entry; return {}; },
    delete() { saved = undefined; return {}; },
  };
  const database = {
    close() {},
    transaction() {
      const tx = { objectStore: () => store };
      queueMicrotask(() => tx.oncomplete());
      return tx;
    },
  };
  globalThis.indexedDB = {
    open() {
      const request = { result: database };
      queueMicrotask(() => request.onsuccess());
      return request;
    },
  };
  const source = await readFile(new URL('../src/ge_advisor/web/static/connect.js', import.meta.url));
  const { connect, disconnect } = await import('data:text/javascript;base64,' + source.toString('base64'));
  const pick = element('c-account');
  const labels = () => pick.options.map(o => o.text);
  const first = folder(account('00001111', 1024), account('00002222', 2048));
  const third = account('00003333', 4096);
  const fourth = account('00004444', 3072);
  const second = folder(third, fourth);

  await connect(first);
  await settle();
  assert.deepEqual(labels(), ['…1111, 1 KB log', '…2222, 2 KB log']);
  assert.equal(pick.value, '1');
  await connect(second);
  await settle();
  assert.deepEqual(labels(), ['…3333, 4 KB log', '…4444, 3 KB log']);
  assert.equal(pick.value, '0');
  const displayed = pick.options;
  refreshStatus();
  assert.equal(pick.options, displayed);
  pick.value = '1';
  pick.change();
  await settle();
  assert.equal(saved.account, fourth);
  assert.equal(pick.options[Number(pick.value)].text, '…4444, 3 KB log');
  await disconnect();
  assert.deepEqual(labels(), []);
  assert.equal(element('c-accounts').hidden, true);
  await connect(first);
  await settle();
  assert.deepEqual(labels(), ['…1111, 1 KB log', '…2222, 2 KB log']);
  assert.equal(pick.value, '1');
});
