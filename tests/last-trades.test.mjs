import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

const script = await readFile(new URL('../src/ge_advisor/web/static/last-trades.js', import.meta.url), 'utf8');

// Waits on the clock, not on event-loop turns: the deploy gate runs on a busy host.
async function until(done, ms = 10000) {
  const deadline = performance.now() + ms;
  while (!done() && performance.now() < deadline) await new Promise(setImmediate);
}

// One side of a [data-mkt] box as the template renders it: the number in <b>, the age in .mkt-a.
function side(name, gp, at) {
  const attrs = new Set();
  const el = {
    dataset: {side: name, at: at == null ? '' : String(at)},
    b: {textContent: gp == null ? '–' : gp.toLocaleString('en-US')},
    age: {dataset: at == null ? {} : {since: String(at)}, textContent: ''},
    closest() { return this.box; },
    querySelector(selector) { return selector === 'b' ? this.b : this.age; },
    hasAttribute(name) { return attrs.has(name); },
    toggleAttribute(name, on) { if (on) attrs.add(name); else attrs.delete(name); },
  };
  return el;
}
function box(item, low, high) {
  const el = {dataset: {mkt: String(item)}, sides: [low, high]};
  low.box = high.box = el;
  return el;
}
function root(boxes) {
  return {
    querySelectorAll(selector) {
      if (selector === '[data-mkt]') return boxes;
      if (selector === '[data-mkt] [data-side]') return boxes.flatMap(b => b.sides);
      throw new Error(selector);
    },
  };
}
const shown = el => [el.b.textContent, el.dataset.at, el.age.dataset.since, el.age.textContent, el.hasAttribute('data-old')];

function page({now = 1000, answers = []} = {}) {
  const document = new EventTarget();
  document.emit = (name, detail) => document.dispatchEvent(new CustomEvent(name, {detail}));
  const boxes = [];
  Object.assign(document, root(boxes));
  const calls = [];
  const clock = {now};
  const timers = [];
  const fetch = (url) => {
    const answer = answers.shift();
    const call = {url};
    calls.push(call);
    return new Promise((resolve, reject) => {
      call.release = () => (answer instanceof Error ? reject(answer) : resolve({ok: answer.ok ?? true, json: async () => answer.body}));
    });
  };
  vm.runInNewContext(script, {
    document, fetch, Intl, setInterval: (fn) => timers.push(fn),
    serverNow: () => clock.now, agoText: (s) => `${Math.floor(s)} s`,
  });
  return {document, boxes, calls, clock, tick: () => timers.forEach(fn => fn())};
}

test('a newer poll rewrites every copy in place and an older section render never steps it back', async () => {
  const p = page({now: 1000, answers: [{body: {561: {low: 166, low_time: 990, high: 170, high_time: 950}}}]});
  // The Sell row and its Do this next copy, both rendered at 165 / 168.
  const row = box(561, side('low', 165, 900), side('high', 168, 940));
  const card = box(561, side('low', 165, 900), side('high', 168, 940));
  p.boxes.push(row, card);
  p.document.emit('DOMContentLoaded');
  p.document.emit('cockpit:prices');
  assert.equal(p.calls[0].url, '/flip/prices?ids=561', 'one request for the ids on screen, deduplicated');
  p.calls[0].release();
  await until(() => row.sides[0].b.textContent === '166');
  for (const b of [row, card]) {
    assert.deepEqual(shown(b.sides[0]), ['166', '990', '990', '10 s', false]);
    assert.deepEqual(shown(b.sides[1]), ['170', '950', '950', '50 s', false]);
  }
  // A section render computed before that poll morphs the row back to 165: corrected at once.
  const older = box(561, side('low', 165, 900), side('high', 168, 940));
  p.boxes.splice(0, 1, older);
  p.document.emit('htmx:afterSwap', {target: older});
  assert.deepEqual(shown(older.sides[0]).slice(0, 2), ['166', '990']);
  // A section render with a newer trade than the poll's is kept and reaches the copy too.
  const newer = box(561, side('low', 1167, 995), side('high', 168, 940));
  p.boxes.splice(0, 1, newer);
  p.document.emit('htmx:afterSwap', {target: newer});
  assert.deepEqual(shown(card.sides[0]).slice(0, 2), ['1,167', '995']);
  assert.deepEqual(shown(newer.sides[1]).slice(0, 2), ['170', '950']);
});

test('a side turns old after 15 minutes on the page clock, and a missing side stays a dash', async () => {
  const p = page({now: 1000, answers: [{body: {2: {low: null, low_time: null, high: 9, high_time: 950}}}]});
  const item = box(2, side('low', null, null), side('high', 8, 100));
  p.boxes.push(item);
  p.document.emit('DOMContentLoaded');
  p.tick();
  assert.equal(item.sides[1].hasAttribute('data-old'), false, 'exactly 900 s is not yet old');
  p.clock.now = 1001;
  p.tick();
  assert.equal(item.sides[1].hasAttribute('data-old'), true);
  p.document.emit('cockpit:prices');
  p.calls[0].release();
  await until(() => item.sides[1].b.textContent === '9');
  assert.deepEqual(shown(item.sides[1]), ['9', '950', '950', '51 s', false], 'a fresh trade is no longer old');
  assert.deepEqual(shown(item.sides[0]), ['–', '', undefined, '', false]);
});

test('polls landing during a request coalesce into one more, and a failed one changes nothing', async () => {
  const p = page({answers: [{ok: false, body: {}}, new Error('offline'), {body: {7: {low: 5, low_time: 999, high: 6, high_time: 999}}}]});
  const item = box(7, side('low', 4, 900), side('high', 5, 900));
  p.boxes.push(item);
  p.document.emit('DOMContentLoaded');
  p.document.emit('cockpit:prices');
  p.document.emit('cockpit:prices');
  p.document.emit('cockpit:prices');
  assert.equal(p.calls.length, 1);
  p.calls[0].release(); // 429 or 5xx: nothing shown changes
  await until(() => p.calls.length === 2);
  assert.equal(p.calls.length, 2, 'three arrivals while busy ask once more, not three times');
  assert.deepEqual(shown(item.sides[0]).slice(0, 2), ['4', '900']);
  p.calls[1].release(); // network error
  await new Promise(setImmediate);
  assert.deepEqual(shown(item.sides[0]).slice(0, 2), ['4', '900']);
  p.document.emit('cockpit:prices');
  assert.equal(p.calls.length, 3, 'a failure leaves the next poll free to ask');
  p.calls[2].release();
  await until(() => item.sides[0].b.textContent === '5');
  p.boxes.length = 0;
  p.document.emit('cockpit:prices');
  assert.equal(p.calls.length, 3, 'nothing on screen: no request');
});
