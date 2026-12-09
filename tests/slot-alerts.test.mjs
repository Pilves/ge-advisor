import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

const script = await readFile(new URL('../src/ge_advisor/web/static/slot-alerts.js', import.meta.url), 'utf8');

function load(navigator = {}) {
  const listeners = {};
  const context = {
    document: {addEventListener: (type, fn) => { listeners[type] = fn; }, getElementById: () => null},
    navigator,
    window: {},
    setTimeout,
    clearTimeout,
    Intl,
    URLSearchParams,
    AbortController,
  };
  vm.createContext(context);
  vm.runInContext(script, context);
  return context.slotAlerts;
}

const sold = {slot: '3', name: 'Death rune', sold: true, step: 'Collect 1.20M'};
const bought = {slot: '5', name: 'Fire rune', sold: false, step: 'Collect, sell at 223'};
const state = (over = {}) => ({online: true, free: 0, done: {}, pick: 'Chaos rune 90 × 18,000', ...over});

test('the first reading is the baseline and an unchanged page says nothing', () => {
  const {changes} = load();
  const now = state({done: {'slot-2/sell_complete/Death rune': sold}});
  assert.equal(changes(null, now), null);
  assert.equal(changes(now, now), null);
});

test('a completed offer names its slot, its step and the next pick', () => {
  const {changes} = load();
  const before = state({done: {'slot-2/sell_complete/Death rune': sold}});
  const after = state({done: {'slot-2/sell_complete/Death rune': sold, 'slot-4/buy_complete/Fire rune': bought}});
  assert.deepEqual({...changes(before, after)}, {
    title: '1 offer done',
    body: 'Slot 5: Fire rune bought · Collect, sell at 223\nNext pick: Chaos rune 90 × 18,000',
  });
});

test('a slot that frees while logged in alerts once; logging in or out does not', () => {
  const {changes} = load();
  assert.deepEqual({...changes(state({free: 1}), state({free: 2}))}, {
    title: '1 slot freed (2 free)',
    body: 'Next pick: Chaos rune 90 × 18,000',
  });
  assert.equal(changes(state({free: 2}), state({free: 1})), null);
  assert.equal(changes(state({online: false, free: 0}), state({free: 3})), null);
  assert.equal(changes(state(), state({online: false, free: 3, done: {k: sold}})), null);
  const both = changes(state(), state({free: 1, pick: null, done: {k: sold}}));
  assert.deepEqual({...both}, {title: '1 offer done · 1 slot freed (1 free)', body: 'Slot 3: Death rune sold · Collect 1.20M'});
});

// A minimal page: elements answer the selectors read() uses.
function el({id, data = {}, text = '', children = {}, closest = null}) {
  return {
    id,
    children,
    dataset: data,
    textContent: text,
    matches: () => false,
    closest: () => closest,
    querySelector: (s) => (Array.isArray(children[s]) ? children[s][0] : children[s]) ?? null,
    querySelectorAll: (s) => children[s] ?? [],
  };
}

test('read takes the page as shown and waits while a part is updating', () => {
  const {read} = load();
  const body = el({id: 'slot-4'});
  const price = el({data: {copy: '223'}});
  const row = el({
    data: {verdict: 'buy_complete'},
    closest: body,
    children: {
      '.c-item .name': el({text: ' Fire rune '}),
      '.slot-no': el({text: '5'}),
      '.act': el({children: {'.act-t': el({text: 'Collect, sell at'}), '[data-copy]': price}}),
    },
  });
  const plan = el({children: {
    '.c-item .name': el({text: 'Chaos rune'}),
    '.c-buy [data-copy]': el({data: {copy: '90'}}),
    '.c-qty [data-copy]': el({data: {copy: '18000'}}),
  }});
  const parts = {
    strip: el({data: {current: '1'}, children: {'[data-free]': el({data: {free: '2'}})}}),
    sell: el({children: {'tr[data-verdict="buy_complete"], tr[data-verdict="sell_complete"]': [row]}}),
    buy: el({children: {'table.plan tbody[id^="plan-"]:not([data-expired])': plan}}),
  };
  const doc = {getElementById: (id) => parts[id] ?? null};
  assert.deepEqual(JSON.parse(JSON.stringify(read(doc))), {
    online: true,
    free: 2,
    done: {'slot-4/buy_complete/Fire rune': {slot: '5', name: 'Fire rune', sold: false, step: 'Collect, sell at 223'}},
    pick: 'Chaos rune 90 × 18,000',
  });
  parts.buy.children['[data-updating], .htmx-request'] = el({});
  assert.equal(read(doc), null);
});

test('without alerts on, the tab does not keep its stream while hidden', () => {
  assert.equal(load().keepsStream(), false);
});

// Web Locks as the browser grants them: one holder, the rest queued, an aborted wait rejected.
function locks() {
  const queue = [];
  let holder = null;
  const grant = () => {
    if (holder || !queue.length) return;
    const next = queue.shift();
    holder = next;
    Promise.resolve(next.callback()).then(() => { holder = null; grant(); });
  };
  return {
    queue,
    request(name, options, callback) {
      return new Promise((resolve, reject) => {
        const entry = {callback};
        options.signal.addEventListener('abort', () => {
          const i = queue.indexOf(entry);
          if (i >= 0) { queue.splice(i, 1); reject(new Error('AbortError')); }
        });
        queue.push(entry);
        grant();
        resolve();
      });
    },
  };
}
const settle = () => new Promise(setImmediate);

test('one tab holds the alerts; switching off before its turn leaves the lock for the others', async () => {
  const shared = locks();
  const first = load({locks: shared});
  const second = load({locks: shared});
  first.set(true);
  second.set(true);
  await settle();
  assert.equal(first.keepsStream(), true);
  assert.equal(second.keepsStream(), false);
  second.set(false); // still waiting: its request is withdrawn
  await settle();
  assert.equal(shared.queue.length, 0);
  first.set(false);
  await settle();
  assert.equal(first.keepsStream(), false);
  const third = load({locks: shared});
  third.set(true);
  await settle();
  assert.equal(third.keepsStream(), true);
  assert.equal(second.keepsStream(), false);
});
