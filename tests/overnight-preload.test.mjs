import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

test('a collapsed Overnight warms at idle, retries quietly and keeps its ready result hot', async () => {
  const file = await readFile(new URL('../src/ge_advisor/web/templates/flip.html', import.meta.url), 'utf8');
  const source = file.split('{% block scripts %}')[1].match(/<script>([\s\S]*?)<\/script>/)[1]
    .replace('{% include "_refresh_errors.js" %}', '');
  const document = {readyState: 'loading', hidden: false};
  const win = new EventTarget(), night = new EventTarget(), calls = [], opens = [];
  const responses = [429, 204, 401];
  let timer, idle, now = 1000, busy = true;
  win.requestIdleCallback = fn => { idle = fn; };
  night.dataset = {preload: '/flip/preload/overnight?budget=20m&slots=2'};
  night.open = false;
  night.hasAttribute = () => true;
  const setup = vm.runInNewContext(source + '\nsetupOvernight', {
    window: win, document, Date: class extends Date { static now() { return now; } },
    addEventListener: win.addEventListener.bind(win),
    setTimeout(fn, delay) { timer = {fn, at: now + Math.max(0, delay)}; return timer; },
    clearTimeout() { timer = null; },
    fetch: async (url, options) => {
      calls.push(url);
      assert.equal(options.priority, 'low');
      return {status: responses.shift(), headers: {get: () => '4'}};
    },
  });
  setup(night, () => busy, el => opens.push(el));
  assert.equal(timer, null);
  document.readyState = 'complete';
  win.dispatchEvent(new Event('load'));
  async function tick() {
    now = timer.at;
    const {fn} = timer;
    timer = null;
    fn();
    const ready = idle;
    idle = null;
    await ready();
  }
  await tick();
  assert.equal(calls.length, 0, 'visible Flip sections have priority');
  document.hidden = true;
  win.dispatchEvent(new Event('visibilitychange'));
  assert.equal(timer, null);
  document.hidden = false;
  busy = false;
  win.dispatchEvent(new Event('visibilitychange'));
  await tick();
  assert.deepEqual(calls, [night.dataset.preload]);
  assert.equal(timer.at - now, 4000, '429 honors Retry-After');
  await tick();
  assert.equal(timer.at - now, 20_000);
  assert.equal(opens.length, 0);
  night.open = true;
  night.dispatchEvent(new Event('toggle'));
  assert.deepEqual(opens, [night]);
  assert.equal(timer, null, 'an open section refreshes normally');
  night.open = false;
  night.dispatchEvent(new Event('toggle'));
  await tick();
  assert.equal(calls.length, 3);
  assert.equal(timer, null, 'authorization refusal stops speculative requests');
});
