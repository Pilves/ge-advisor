import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

// connect.js wires its page up when loaded; any element will do for the pure snapshotPayload.
const element = () => new Proxy({ dataset: {}, style: {}, options: [] }, {
  get: (target, key) => (key in target ? target[key] : () => {}),
});
globalThis.document = { getElementById: element, querySelector: element, querySelectorAll: () => [] };
globalThis.window = { isSecureContext: true };
globalThis.addEventListener = () => {};
globalThis.setInterval = () => 0;
globalThis.setTimeout = () => 0;
globalThis.fetch = async () => ({ ok: false, status: 503 });
const source = await readFile(new URL('../src/ge_advisor/web/static/connect.js', import.meta.url));
const { snapshotPayload } = await import('data:text/javascript;base64,' + source.toString('base64'));

function state(bank, bankLoaded = true) {
  return {schema: 1, timestamp: 1_800_000_000_000, loggedIn: true, bankLoaded,
          bankLastSeenTimestamp: 1_799_999_000_000, inventoryLoaded: false,
          grandExchange: {loaded: true, offers: {}}, bank};
}

test('banked items are sent by id, coins and placeholders left out', () => {
  const payload = snapshotPayload(state({items: {
    0: {id: 995, quantity: 5_000_000}, 1: {id: 5304, quantity: 6}, 2: {id: 12627, quantity: 1},
    3: {id: 451, quantity: 0}, 4: {id: 13204, quantity: 3},
  }}));
  assert.deepEqual(payload.bank, [{item_id: 5304, qty: 6}, {item_id: 12627, qty: 1}]);
  assert.equal(payload.bank_cash, 5_003_000);
});

test('an unseen or unreadable bank sends no bank and never holds back the snapshot', () => {
  assert.equal('bank' in snapshotPayload(state({items: {0: {id: 5304, quantity: 6}}}, false)), false);
  const odd = snapshotPayload(state({items: {0: {id: 5304, quantity: 1.5}}}));
  assert.equal('bank' in odd, false);
  assert.equal(odd.bank_loaded, true);
});
