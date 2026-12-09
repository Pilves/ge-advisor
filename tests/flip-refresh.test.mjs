import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

function events() {
  const target = new EventTarget();
  target.emit = (name, detail) => target.dispatchEvent(new CustomEvent(name, {detail}));
  return target;
}

// Waits on the clock, not on event-loop turns: the deploy gate runs on a busy host.
async function until(done, ms = 10000) {
  const deadline = performance.now() + ms;
  while (!done() && performance.now() < deadline) await new Promise(setImmediate);
}

const nextSteps = await readFile(new URL('../src/ge_advisor/web/static/next-steps.js', import.meta.url), 'utf8');

function listOf(...cards) {
  const list = {
    children: [], get childElementCount() { return this.children.length; },
    replaceChildren() { for (const card of [...this.children]) card.remove(); },
    insertBefore(card, at) {
      card.remove();
      this.children.splice(at ? this.children.indexOf(at) : this.children.length, 0, card);
      card.parentNode = this;
    },
  };
  for (const card of cards) list.insertBefore(card, null);
  return list;
}
function card(source, id, signature) {
  return {
    dataset: {source, key: source + '/' + id, signature},
    remove() {
      if (this.parentNode) this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1);
      this.parentNode = null;
    },
    replaceWith(next) { this.parentNode.insertBefore(next, this); this.remove(); },
  };
}
test('pending reads keep usable cards and retire a confirmed sale or unfunded bid', () => {
  const sale = card('sell', 'held-561', 'List Nature rune');
  const bid = card('buy', 'plan-440', 'Bid iron ore');
  const list = listOf(sale, bid);
  const message = {}, empty = {querySelector: () => message};
  const todo = {setAttribute(key, value) { this[key] = value; }, querySelector: selector => selector === 'ol' ? list : empty};
  const panels = {todo, start: {}};
  for (const id of ['strip', 'sell', 'buy']) {
    panels[id] = {id, dataset: {linked: '1', current: '1', gameAt: '100', marketAt: '100'},
      querySelector() { return this.marker; }, querySelectorAll: () => []};
  }
  const document = events();
  document.getElementById = id => panels[id];
  vm.runInNewContext(nextSteps, {document});
  const request = id => {
    const detail = {xhr: {}, target: panels[id], shouldSwap: true};
    document.emit('htmx:beforeRequest', detail);
    return detail;
  };
  const staleSell = request('sell');
  document.emit('cockpit:data-change');
  assert.equal(todo['aria-busy'], 'true');
  assert.deepEqual(list.children, [sale, bid]);
  document.emit('htmx:beforeSwap', staleSell);
  assert.equal(staleSell.shouldSwap, false);

  panels.sell.marker = {};
  document.emit('htmx:afterSwap', request('sell'));
  assert.deepEqual(list.children, [sale, bid], 'unverified intermediate rows cannot retire a card');
  panels.sell.dataset.sellVerified = '1';
  document.emit('htmx:afterSwap', request('sell'));
  assert.deepEqual(list.children, [bid], 'actual sale removed while independent buy is still usable');
  panels.buy.marker = {};
  document.emit('htmx:afterSwap', request('buy'));
  assert.deepEqual(list.children, [bid], 'ordinary pending buy keeps the displayed card');
  panels.buy.dataset.buyFundingPending = '1';
  document.emit('htmx:afterSwap', request('buy'));
  assert.deepEqual(list.children, [], 'a withdrawn buy loses its copyable card while the worker is pending');
  delete panels.buy.dataset.buyFundingPending;
  panels.buy.marker = null;
  panels.sell.marker = null;
  document.emit('htmx:afterSwap', request('sell'));
  document.emit('htmx:afterSwap', request('buy'));
  panels.strip.dataset.gameAt = '110'; // An unchanged plugin save advances only the strip.
  document.emit('htmx:afterSwap', request('strip'));
  assert.equal(todo['aria-busy'], 'false');
  assert.equal(message.textContent, 'No offers need action right now.');
});

test('new Bridge cash withdraws copyable buys even when the ticket sections arrive later', () => {
  const bid = card('buy', 'plan-440', 'Bid iron ore');
  const list = listOf(bid);
  const message = {}, empty = {querySelector: () => message};
  const panels = {start: {}, todo: {setAttribute() {}, querySelector: s => s === 'ol' ? list : empty}};

  for (const id of ['strip', 'buy', 'daylow', 'sell']) {
    const fields = {disabled: false}, note = {hidden: true};
    panels[id] = {id, dataset: {gameAt: '100'}, fields, note, querySelectorAll: () => [],
      querySelector: s => s === '.ticket-list' ? fields : s === '.funding-note' ? note : null};
  }
  Object.assign(panels.strip.dataset, {linked: '1', current: '1', budget: '30000', slots: '1'});
  Object.assign(panels.buy.dataset, {requiredGp: '29000', requiredSlots: '1'});
  Object.assign(panels.daylow.dataset, {requiredGp: '29760', requiredSlots: '1'});
  panels.daylow.hidden = false;
  const document = events();
  document.getElementById = id => panels[id];
  document.createElement = () => ({setAttribute() {}});
  const refreshes = [];
  const htmx = {trigger: (el, event) => refreshes.push([el.id, event])};
  vm.runInNewContext(nextSteps, {document, htmx});
  const request = id => {
    const detail = {xhr: {}, target: panels[id], shouldSwap: true};
    document.emit('htmx:beforeRequest', detail);
    return detail;
  };
  const obsoleteDip = request('daylow');
  document.emit('cockpit:data-change');
  document.emit('htmx:beforeSwap', obsoleteDip);
  assert.equal(obsoleteDip.shouldSwap, false, 'a dip request predating the data change cannot restore old buttons');
  const slowDip = request('daylow');
  const funding = request('strip');
  document.emit('htmx:afterSwap', funding);
  assert.deepEqual(list.children, [bid], 'tickets still fit the last known cash');
  assert.deepEqual(refreshes, []);
  Object.assign(panels.strip.dataset, {gameAt: '110', budget: '100'});
  document.emit('htmx:afterSwap', request('strip'));
  assert.deepEqual(list.children, [], 'the stale budget loses its mirrored card');
  assert.equal(panels.buy.fields.disabled, true, 'previous offers stay readable with their controls disabled');
  assert.equal(panels.buy.note.hidden, false);
  assert.equal(panels.daylow.hidden, false);
  assert.equal(panels.daylow.fields.disabled, true);
  assert.deepEqual(refreshes, [['buy', 'cockpit-refresh'], ['daylow', 'cockpit-refresh']]);

  // Same request generation: the older Day Low calculation arrives after the cash update.
  delete panels.daylow.dataset.buyFundingPending;
  panels.daylow.fields.disabled = false;
  panels.daylow.dataset.requiredGp = '29760';
  document.emit('htmx:afterSwap', slowDip);
  assert.equal(panels.daylow.fields.disabled, true, 'a late fragment cannot re-enable the unpayable dip');
  Object.assign(panels.strip.dataset, {budget: '40000', slots: '0'});
  delete panels.daylow.dataset.buyFundingPending;
  panels.daylow.fields.disabled = false;
  panels.daylow.dataset.requiredGp = '29760';
  document.emit('htmx:afterSwap', request('daylow'));
  assert.equal(panels.daylow.fields.disabled, true, 'a funded dip also needs a usable GE slot');
  // A native buy just spent coins with no new board yet. Even a next-up row has no
  // reliable cash comparison; stale Strip can already withdraw it before fresh Buy arrives.
  delete panels.buy.dataset.requiredGp;
  delete panels.buy.dataset.buyFundingPending;
  delete panels.daylow.dataset.buyFundingPending;
  panels.daylow.fields.disabled = false;
  panels.strip.dataset.buySnapshotPending = '1';
  panels.strip.querySelector = s => s === '[data-updating]' ? {} : null;
  document.emit('htmx:afterSwap', request('strip'));
  assert.equal(panels.buy.dataset.buyFundingPending, '1');
  assert.equal(panels.daylow.fields.disabled, true);
});

test('a pending computation keeps the shown "Do this next" text; only a first load says updating', () => {
  const list = listOf();
  const message = {textContent: ''}, empty = {querySelector: () => message};
  const todo = {setAttribute(key, value) { this[key] = value; }, querySelector: selector => selector === 'ol' ? list : empty};
  const panels = {todo, start: {}};
  for (const id of ['strip', 'sell', 'buy']) {
    panels[id] = {id, dataset: {linked: '1', current: '1'}, querySelector: () => null, querySelectorAll: () => []};
  }
  const document = events();
  document.getElementById = id => panels[id];
  vm.runInNewContext(nextSteps, {document});
  document.emit('cockpit:data-change');
  assert.equal(message.textContent, 'Updating your offers and prices…', 'nothing to keep yet');
  for (const id of ['strip', 'sell', 'buy']) {
    const detail = {xhr: {}, target: panels[id]};
    document.emit('htmx:beforeRequest', detail);
    document.emit('htmx:afterSwap', detail);
  }
  assert.equal(message.textContent, 'No offers need action right now.');
  document.emit('cockpit:data-change');
  assert.equal(todo['aria-busy'], 'true');
  assert.equal(message.textContent, 'No offers need action right now.');
  // What the shown plan says is kept current, never an older text.
  panels.strip.dataset.marketStale = '1';
  document.emit('cockpit:data-change');
  assert.equal(message.textContent, 'Waiting for fresh market prices.');
});

test('a sign-in message written before the game linked does not outlive the link', () => {
  const list = listOf();
  const message = {textContent: ''}, empty = {querySelector: () => message};
  const todo = {setAttribute() {}, querySelector: selector => selector === 'ol' ? list : empty};
  const pending = {};
  const panels = {todo, start: {}, strip: {id: 'strip', dataset: {linked: '0'}, querySelector: () => null}};
  for (const id of ['sell', 'buy']) panels[id] = {id, dataset: {}, querySelector: () => pending[id], querySelectorAll: () => []};
  const document = events();
  document.getElementById = id => panels[id];
  vm.runInNewContext(nextSteps, {document});
  document.emit('DOMContentLoaded');
  assert.equal(message.textContent, 'Log in and sync GE Bridge to see your next steps.');
  // The game links; Buy is still being worked out.
  Object.assign(panels.strip.dataset, {linked: '1', current: '1'});
  pending.buy = {};
  const detail = {xhr: {}, target: panels.strip};
  document.emit('htmx:beforeRequest', detail);
  document.emit('htmx:afterSwap', detail);
  assert.equal(message.textContent, 'Updating your offers and prices…');
});

test('unchanged cards stay in place when another quote changes or a sibling disappears', () => {
  const document = events();
  const reconcile = vm.runInNewContext(nextSteps + '\nreconcileCards', {document});
  const sold = card('sell', 'held-561', 'Nature rune');
  const edited = card('sell', 'slot-0', 'Old price');
  const steady = card('buy', 'plan-440', '100 GP');
  const list = listOf(sold, edited, steady);
  const amended = card('sell', 'slot-0', 'New occupant in the same slot');
  amended.dataset.action = 'replacement item';
  const extra = card('buy', 'plan-1', '20 GP');
  reconcile(list, [amended, card('buy', 'plan-440', '100 GP'), extra]);
  assert.deepEqual(list.children, [amended, steady, extra]);
  assert.equal(list.children[1], steady);
});
test('an amended same-item card keeps the other copied value and the existing buttons', () => {
  function quote(price, qty) {
    const result = card('sell', 'slot-0', price + '/' + qty);
    result.dataset.action = 'Nature rune: List at / Sell price / Qty';
    result.childNodes = [price, qty].map(value => ({dataset: {copy: value}}));
    result.querySelectorAll = () => result.childNodes.filter(button => 'copied' in button.dataset);
    return result;
  }
  const document = events();
  // Vendored Idiomorph updates the existing nodes' attributes; the cockpit owns copy feedback.
  const Idiomorph = {morph(target, children, options) {
    assert.equal(options.morphStyle, 'innerHTML');
    children.forEach((button, i) => { target.childNodes[i].dataset.copy = button.dataset.copy; });
  }};
  const reconcile = vm.runInNewContext(nextSteps + '\nreconcileCards', {document, Idiomorph});
  const held = quote('100', '20'), list = listOf(held);
  const [priceButton, qtyButton] = held.childNodes;
  priceButton.dataset.copied = '100';
  qtyButton.dataset.copied = '20';
  reconcile(list, [quote('108', '20')], 'sell');
  assert.equal(list.children[0], held);
  assert.equal(held.childNodes[1], qtyButton);
  assert.equal(qtyButton.dataset.copied, '20');
  assert.equal(priceButton.dataset.copied, undefined);
  priceButton.dataset.copied = '108';
  reconcile(list, [quote('108', '18')]);
  assert.equal(held.childNodes[0], priceButton);
  assert.equal(priceButton.dataset.copied, '108');
  assert.equal(qtyButton.dataset.copied, undefined);
});

test('a focused copy button can refresh, a selected price waits, and polling coalesces slow renders', async () => {
  const file = await readFile(new URL('../src/ge_advisor/web/templates/flip.html', import.meta.url), 'utf8');
  const errors = await readFile(new URL('../src/ge_advisor/web/templates/_refresh_errors.js', import.meta.url), 'utf8');
  const script = file.split('{% block scripts %}')[1].match(/<script>([\s\S]*?)<\/script>/)[1]
    .replace('{% include "_refresh_errors.js" %}', errors);
  const doc = events(), window = events(), timers = [], button = {matches: () => false};
  const section = {
    id: 'sell', dataset: {section: 'sell'}, pendingRequest: false, waitMarker: null,
    contains: el => el === button, matches: selector => selector === '.htmx-request' && section.pendingRequest,
    closest: () => section, querySelector: selector => selector.startsWith('i[') ? section.waitMarker : null,
  };
  doc.activeElement = button;
  doc.querySelectorAll = selector => selector === '[data-section]' ? [section] : [];
  doc.getElementById = id => id === 'sell' ? section : null;
  doc.querySelector = () => null;
  doc.visibilityState = 'visible';
  const selection = {isCollapsed: true, anchorNode: button, focusNode: button};
  window.getSelection = () => selection;
  let stream, requests = 0;
  window.EventSource = class {static CLOSED = 2; constructor() {stream = events(); stream.readyState = 0; return stream;}};
  vm.runInNewContext(script, {
    document: doc, window, Event, EventSource: window.EventSource, addEventListener: window.addEventListener.bind(window),
    Idiomorph: {defaults: {callbacks: {}}}, htmx: {trigger: () => requests++}, serverNow: () => 100,
    queueMicrotask, setInterval: (callback, period) => timers.push({callback, period}),
  });
  const tick = period => timers.filter(t => t.period === period).forEach(t => t.callback());
  window.emit('DOMContentLoaded');
  stream.emit('open');
  assert.equal(requests, 1, 'initial subscription catches changes since the HTML was rendered');
  selection.isCollapsed = false;
  const update = Object.assign(new Event('sync'), {data: '["bridge"]'});
  stream.dispatchEvent(update);
  assert.equal(requests, 1);
  assert.ok('pending' in section.dataset);
  selection.isCollapsed = true;
  tick(1000);
  assert.equal(requests, 2);
  assert.ok(!('pending' in section.dataset));
  section.pendingRequest = true;
  stream.dispatchEvent(update);
  stream.dispatchEvent(update);
  assert.equal(requests, 2);
  section.pendingRequest = false;
  doc.emit('htmx:afterRequest', {target: section});
  await Promise.resolve();
  assert.equal(requests, 3, 'a burst during one render causes one follow-up');
  section.waitMarker = {matches: () => true};
  stream.dispatchEvent(update);
  assert.equal(requests, 3, 'a scheduled wait request can satisfy the change');
  doc.emit('htmx:beforeRequest', {target: section, elt: section.waitMarker});
  section.waitMarker = null;
  doc.emit('htmx:afterRequest', {target: section});
  await Promise.resolve();
  assert.equal(requests, 3, 'no extra request after that wait completes');
  stream.emit('error');
  section.pendingRequest = true;
  tick(5000);
  assert.equal(requests, 3);
  section.pendingRequest = false;
  tick(5000);
  assert.equal(requests, 4);
  const find = section.querySelector;
  let undo = true;
  section.querySelector = selector => selector.includes('.ignore-btn') && undo ? button : find(selector);
  const ignore = {classList: {contains: name => name === 'ignore-btn'}, closest: () => section, matches: () => false};
  doc.emit('htmx:beforeRequest', {elt: ignore, target: section});
  stream.dispatchEvent(update);
  assert.equal(requests, 4, 'a background refresh gives the player time to use Undo');
  undo = false;
  tick(1000);
  assert.equal(requests, 5, 'the section resumes when the Undo line has been used');
  doc.hidden = true;
  tick(5000);
  assert.equal(requests, 5);
});

test('"no change yet" keeps a section as shown and waits; a placeholder never replaces its rows', async () => {
  const file = await readFile(new URL('../src/ge_advisor/web/templates/flip.html', import.meta.url), 'utf8');
  const errors = await readFile(new URL('../src/ge_advisor/web/templates/_refresh_errors.js', import.meta.url), 'utf8');
  const script = file.split('{% block scripts %}')[1].match(/<script>([\s\S]*?)<\/script>/)[1]
    .replace('{% include "_refresh_errors.js" %}', errors);
  const doc = events(), window = events(), row = {};
  const section = {
    id: 'sell', dataset: {section: 'sell'}, contains: () => false, closest: () => section,
    inFlight: false, matches: selector => selector === '[data-section]' || selector === '.htmx-request' && section.inFlight,
    querySelector: selector => selector === 'tbody[id]' ? row : null,
  };
  doc.querySelectorAll = selector => selector === '[data-section]' ? [section] : [];
  doc.getElementById = id => id === 'sell' ? section : null;
  doc.querySelector = () => null;
  doc.visibilityState = 'hidden';
  window.getSelection = () => ({isCollapsed: true});
  const waits = [];
  let refreshes = 0;
  vm.runInNewContext(script, {
    document: doc, window, Event, addEventListener: window.addEventListener.bind(window),
    Idiomorph: {defaults: {callbacks: {}}}, serverNow: () => 100, queueMicrotask, setInterval() {},
    showAppMessage() {},
    htmx: {trigger: () => refreshes++, ajax: (verb, url, options) => waits.push([verb, url, options.target.id, options.swap])},
  });
  window.emit('DOMContentLoaded');
  const header = name => name === 'X-Cockpit-Wait' ? '/flip/section/sell?wait=1' : null;
  doc.emit('htmx:afterRequest', {target: section, xhr: {status: 204, getResponseHeader: header}});
  await until(() => waits.length > 0);
  assert.deepEqual(waits, [['GET', '/flip/section/sell?wait=1', 'sell', 'morph:outerHTML']]);
  // New data arrives while that wait is in flight: its "no change yet" is followed by a plain
  // request, which can already drop a sold row, not by another wait.
  section.inFlight = true;
  const click = new Event('click');
  Object.defineProperty(click, 'target', {value: {closest: selector => selector === '[data-refresh-all]' ? {} : null}});
  window.dispatchEvent(click);
  assert.equal(refreshes, 0);
  section.inFlight = false;
  doc.emit('htmx:afterRequest', {target: section, xhr: {status: 204, getResponseHeader: header}});
  await until(() => refreshes > 0);
  assert.equal(refreshes, 1);
  assert.equal(waits.length, 1);
  const swap = html => {
    const detail = {target: section, xhr: {status: 200}, serverResponse: html, shouldSwap: true};
    doc.emit('htmx:beforeSwap', detail);
    return detail.shouldSwap;
  };
  assert.equal(swap('<section id="sell"><p class="empty" data-placeholder>Updating your inventory and offers…</p></section>'), false);
  assert.equal(swap('<section id="sell"><table><tbody id="slot-0"></tbody></table></section>'), true);
  section.querySelector = () => null;
  assert.equal(swap('<details id="overnight"><p class="empty" data-placeholder>Loading…</p></details>'), true, 'first load');
});

test('clipboard confirmation names the value actually written if a quote changes during the copy', async () => {
  const base = await readFile(new URL('../src/ge_advisor/web/templates/base.html', import.meta.url), 'utf8');
  const script = base.match(/<script>([\s\S]*?)<\/script>/)[1];
  const handlers = [], live = {}, writes = [];
  let finish;
  vm.runInNewContext(script, {
    document: {getElementById: () => live, querySelectorAll: () => []},
    navigator: {clipboard: {writeText(value) { writes.push(value); return new Promise(resolve => { finish = resolve; }); }}},
    addEventListener(type, handler) { if (type === 'click') handlers.push(handler); },
    setInterval() {},
  });
  const button = {isConnected: true, matches: () => false, dataset: {copy: '100', copyLabel: 'Sell price'}};
  const click = () => Promise.all(handlers.map(fn => fn({target: {closest: selector => selector === 'button[data-copy]' ? button : null}})));
  const previous = click();
  button.dataset.copy = '108';
  finish();
  await previous;
  assert.deepEqual(writes, ['100']);
  assert.equal(live.textContent, 'Sell price copied: 100');
  assert.equal(button.dataset.copied, undefined);
  const current = click();
  finish();
  await current;
  assert.equal(button.dataset.copied, '108');
  button.dataset.privateCopy = '';
  const privateCopy = click();
  finish();
  await privateCopy;
  assert.equal(live.textContent, 'Copied to clipboard.');
  assert.equal(writes.at(-1), '108');
});

test('an expired day ticket stays readable and cannot be copied after a delayed swap', () => {
  let now = 100;
  let rows = [];
  const row = (id, end) => ({
    id: 'plan-' + id, dataset: {exitUntil: String(end)}, button: {disabled: false},
    hasAttribute() { return 'expired' in this.dataset; },
    querySelectorAll() { return [this.button]; },
    querySelector() { return {append() {}}; },
  });
  const pane = {id: 'buy', dataset: {}, querySelector: () => null,
    querySelectorAll: selector => selector === 'tbody[data-exit-until]' ? rows : []};
  const handlers = {};
  const document = {createElement: () => ({}), getElementById: id => id === 'buy' ? pane : null,
    addEventListener(name, fn) { handlers[name] = fn; }};
  const context = vm.createContext({document, serverNow: () => now});
  vm.runInContext(nextSteps, context);
  const expire = t => vm.runInContext('expireDayBuys(' + t + ')', context);
  rows = [row(1, 101), row(2, 401)];
  assert.equal(expire(100), false, 'the inclusive last second is still usable');
  const expired = rows[0];
  const event = {target: {closest: selector => selector === '[data-exit-until]' ? expired : {}},
    preventDefault() { this.cancelled = true; }, stopImmediatePropagation() {}};
  now = 101;
  handlers.click(event);
  assert.equal(event.cancelled, true);
  assert.deepEqual(rows.map(r => r.button.disabled), [true, false]);
  assert.equal(expire(101), false, 'the timer does not keep requesting the same expired quote');
  rows[0] = row(1, 101); // An older response restores the prior markup.
  assert.equal(expire(100), true, 'an earlier server timestamp cannot re-enable a withdrawn bid');
  assert.deepEqual(rows.map(r => r.button.disabled), [true, false]);
});
