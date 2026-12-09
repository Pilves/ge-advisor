import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

const code = await readFile(new URL('../src/ge_advisor/web/templates/_refresh_errors.js', import.meta.url), 'utf8');
function cockpit() {
  let now = 100_000;
  const doc = new EventTarget(), banner = {textContent: '', hidden: true};
  const panels = new Map();
  for (const [id, name] of [['sell', 'Sell & offers'], ['buy', 'Buy now']]) {
    panels.set(id, {id, dataset: {section: id}, updating: null,
      querySelector(selector) { return selector === 'h2' ? {textContent: name} : this.updating; }});
  }
  doc.getElementById = id => id === 'refresh-problems' ? banner : panels.get(id);
  const clock = class extends Date {static now() { return now; }};
  const {failures, display} = vm.runInNewContext(code + '\ntrackSectionRefreshes()', {document: doc, Date: clock});
  function emit(name, detail) {
    const event = new CustomEvent('htmx:' + name, {detail, bubbles: true});
    doc.dispatchEvent(event);
    return event.cancelBubble;
  }
  function request(id, status, {verb = 'get', header = null, path = '/flip/section/' + id} = {}) {
    const detail = {target: panels.get(id), xhr: {status, getResponseHeader: () => header}, requestConfig: {verb}, pathInfo: {requestPath: path}};
    emit('beforeRequest', detail);
    return detail;
  }
  return {banner, panels, failures, emit, request, advance(ms) { now += ms; display(); }};
}

test('repeated 429s retry quietly until a fresh matching swap confirms recovery', () => {
  const {banner, panels, failures, emit, request, advance} = cockpit();
  const oldSuccess = request('sell', 200);
  assert.equal(emit('responseError', request('sell', 429, {header: '3'})), true);
  assert.equal(failures.get('sell').retryAt, 103_000);
  assert.equal(banner.hidden, true);
  emit('afterSwap', request('buy', 200));
  emit('afterSwap', oldSuccess);
  assert.ok(failures.has('sell'));
  advance(3000);
  emit('responseError', request('sell', 429));
  assert.equal(banner.hidden, true);
  assert.equal(failures.get('sell').retryAt, 107_000);
  emit('afterSwap', request('sell', 204));
  panels.get('sell').updating = {};
  emit('afterSwap', request('sell', 200));
  assert.ok(failures.has('sell'));
  panels.get('sell').updating = null;
  emit('afterSwap', request('sell', 200, {path: '/flip/section/sell?wait=1'}));
  assert.equal(failures.size, 0);
  assert.equal(banner.hidden, true);
});

test('the ignored list retries a busy read without treating an account change as retryable', () => {
  const {panels, failures, emit, request} = cockpit();
  panels.set('ignored-items', {id: 'ignored-items', dataset: {}, querySelector: () => null});
  emit('responseError', request('ignored-items', 429, {path: '/ignored', header: '2'}));
  assert.equal(failures.get('ignored-items').retryAt, 102_000);
  assert.equal(emit('responseError', request('ignored-items', 503, {path: '/ignored/1/add', verb: 'post'})), false);
  emit('afterSwap', request('ignored-items', 200, {path: '/ignored'}));
  assert.equal(failures.size, 0);
});

test('a long server-requested retry delay stays quiet', () => {
  const {banner, failures, emit, request, advance} = cockpit();
  emit('responseError', request('sell', 429, {header: '30'}));
  advance(29_999);
  assert.equal(banner.hidden, true);
  assert.equal(failures.get('sell').retryAt, 130_000);
});

test('transport failures and timeouts retry; denied, unrelated and mutation requests stay distinct', () => {
  const {banner, failures, emit, request} = cockpit();
  emit('sendError', request('sell', 0));
  emit('timeout', request('buy', 0));
  assert.equal(failures.size, 2);
  assert.equal(banner.hidden, true);
  emit('responseError', request('sell', 503));
  assert.equal(banner.hidden, true);
  emit('afterSwap', request('sell', 200));
  assert.doesNotMatch(banner.textContent, /Sell/);
  emit('responseError', request('buy', 401));
  assert.equal(failures.get('buy').retryAt, Infinity);
  assert.match(banner.textContent, /Access to Buy now was denied/);
  const login = request('buy', 200);
  login.pathInfo.responsePath = '/access';
  emit('beforeSwap', login);
  assert.equal(login.shouldSwap, false, 'a redirected login page cannot replace a price panel');
  emit('responseError', login);
  assert.equal(failures.get('buy').code, 401);
  const write = request('buy', 503, {verb: 'post', path: '/holdings/1/dismiss'});
  assert.equal(emit('responseError', write), false);
  assert.equal(emit('responseError', request('buy', 503, {path: '/other'})), false);
  assert.equal(failures.get('buy').code, 401);
  const readValidation = request('buy', 422);
  emit('beforeSwap', readValidation);
  assert.equal(readValidation.shouldSwap, false);
  assert.equal(readValidation.isError, true);
  const inlineValidation = request('buy', 422, {verb: 'post'});
  emit('beforeSwap', inlineValidation);
  assert.equal(inlineValidation.isError, undefined);
});

const basePage = await readFile(new URL('../src/ge_advisor/web/templates/base.html', import.meta.url), 'utf8');
const sharedScript = basePage.match(/<script>([\s\S]*?)<\/script>/)[1];

function pageHandlers(context = {}) {
  const handlers = new Map(), messages = [];
  vm.runInNewContext(sharedScript + '\nshowAppMessage = message => messages.push(message);', {
    addEventListener(type, fn) { handlers.set(type, fn); }, setInterval() {}, messages,
    document: {addEventListener() {}, getElementById: () => null}, ...context,
  });
  return {handlers, messages};
}

test('the shared page shows a toast only for a failed write', () => {
  const {handlers, messages} = pageHandlers();
  for (const name of ['responseError', 'sendError', 'timeout']) {
    const type = 'htmx:' + name;
    const emit = verb => handlers.get(type)({type, detail: {requestConfig: {verb}}});
    emit('get');
    assert.equal(messages.length, 0);
    emit('post');
    assert.match(messages.pop(), /before retrying/);
  }
});

test('a failed keep restores the checkbox and a confirmed hold updates the open view once', async () => {
  let status = 503;
  const updates = [];
  const {handlers, messages} = pageHandlers({
    Event, document: {dispatchEvent: e => updates.push(e.type)},
    fetch: async (url, options) => {
      assert.equal(url, '/holdings/1/hold');
      assert.equal(options.method, 'POST');
      return {status};
    },
  });
  const target = {matches: () => true, checked: true, dataset: {holdUrl: '/holdings/1/hold'}};
  await handlers.get('change')({target});
  assert.deepEqual(updates, []);
  assert.equal(target.checked, false);
  assert.equal(target.disabled, false);
  assert.match(messages[0], /Could not confirm the hold/);
  status = 204;
  target.checked = true;
  await handlers.get('change')({target});
  assert.deepEqual(updates, ['holdings-changed']);
});

test('dismiss and Undo refresh holdings in place', async () => {
  const updates = [], actions = [], requests = [];
  const handlers = new Map();
  vm.runInNewContext(sharedScript + '\nshowAppMessage = (msg, err, action) => actions.push(action);', {
    Event, actions, document: {dispatchEvent: e => updates.push(e.type)},
    addEventListener: (type, fn) => handlers.set(type, fn), setInterval() {},
    fetch: async (url, opts) => { requests.push([url, opts.method]); return {ok: true}; },
  });
  handlers.get('holding-dismissed')({detail: {item_id: 1, name: 'Example'}});
  assert.equal(actions[0].label, 'Undo');
  await actions[0].run();
  assert.deepEqual(requests, [['/holdings/1/restore', 'POST']]);
  assert.deepEqual(updates, ['holdings-changed', 'holdings-changed']);
});

test('Undo stays available and dismissing it returns keyboard focus after the row disappears', () => {
  const timers = [];
  const section = {id: 'holdings', querySelector: () => heading};
  const source = {isConnected: true, matches: () => true, closest: () => section};
  const document = {activeElement: source, getElementById: id => elements[id]};
  const heading = {setAttribute() {}, focus() { document.activeElement = this; }};
  const undo = {focus() { document.activeElement = this; }};
  const message = {
    hidden: true, classList: {toggle() {}}, querySelector: () => ({}),
    contains: el => el === undo,
  };
  const elements = {'app-message': message, 'app-action': undo, holdings: section};
  const context = vm.createContext({
    document, addEventListener() {}, setInterval() {}, clearTimeout() {},
    setTimeout: (fn, delay) => timers.push(delay),
  });
  vm.runInContext(sharedScript, context);
  context.showAppMessage('Example removed.', false, {label: 'Undo', run() {}});
  assert.equal(message.hidden, false);
  assert.deepEqual(timers, []);
  assert.equal(document.activeElement, undo);
  source.isConnected = false;
  context.dismissAppMessage();
  assert.equal(message.hidden, true);
  assert.equal(document.activeElement, heading);
});
