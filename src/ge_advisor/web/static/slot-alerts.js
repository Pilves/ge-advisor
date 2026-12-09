// Slot alerts (r68 U2): opt-in per account (#slot-alerts, POST /flip/alerts). While GE Bridge says
// you are logged in, an offer that completes or a slot that frees plays a short tone and shows a
// browser notification with the step and the next pick as Buy now sizes it. The page only alerts
// the person; nothing here touches the game. One tab per browser plays them (a Web Lock), and that
// tab keeps its stream while hidden (flip.html), so an alert also arrives behind the game window.
(() => {
  const LOCK = 'ge-advisor-slot-alerts';
  const fmt = new Intl.NumberFormat('en-US');
  let on = false, held = false, release = null, pending = null, seen = null, timer = 0, audio = null;
  // Another tab of this browser that switches alerts tells this one.
  const channel = 'BroadcastChannel' in globalThis ? new BroadcastChannel(LOCK) : null;

  const text = (el) => (el?.textContent || '').replace(/\s+/g, ' ').trim();
  const copied = (el) => (el?.dataset.copy ? fmt.format(Number(el.dataset.copy)) : '');

  // What the page shows now, or null while a part is still updating.
  function read(doc) {
    const strip = doc.getElementById('strip');
    const sell = doc.getElementById('sell');
    const buy = doc.getElementById('buy');
    if (!strip || !sell || !buy) return null;
    if ([strip, sell, buy].some((el) => el.querySelector('[data-updating], .htmx-request') || el.matches('.htmx-request'))) return null;
    const done = {};
    for (const row of sell.querySelectorAll('tr[data-verdict="buy_complete"], tr[data-verdict="sell_complete"]')) {
      const body = row.closest('tbody');
      const name = text(row.querySelector('.c-item .name'));
      const step = row.querySelector('.act');
      done[`${body?.id}/${row.dataset.verdict}/${name}`] = {
        slot: text(row.querySelector('.slot-no')),
        name,
        sold: row.dataset.verdict === 'sell_complete',
        step: [text(step?.querySelector('.act-t')), copied(step?.querySelector('[data-copy]'))].filter(Boolean).join(' '),
      };
    }
    const first = !buy.dataset.buyFundingPending && buy.querySelector('table.plan tbody[id^="plan-"]:not([data-expired])');
    const pick = first && `${text(first.querySelector('.c-item .name'))} ${copied(first.querySelector('.c-buy [data-copy]'))} × ${copied(first.querySelector('.c-qty [data-copy]'))}`;
    return {
      online: strip.dataset.current === '1',
      free: Number(strip.querySelector('[data-free]')?.dataset.free || 0),
      done,
      pick: pick || null,
    };
  }

  // The alert for going from `prev` to `next` (read() results), or null. The first reading is
  // the baseline: what was on screen when the page opened is not news.
  function changes(prev, next) {
    if (!prev || !next || !next.online) return null;
    const lines = [];
    const fresh = Object.entries(next.done).filter(([key]) => !(key in prev.done)).map(([, d]) => d);
    for (const d of fresh) lines.push(`${d.slot ? `Slot ${d.slot}: ` : ''}${d.name} ${d.sold ? 'sold' : 'bought'}${d.step ? ` · ${d.step}` : ''}`);
    const freed = prev.online && next.free > prev.free ? next.free - prev.free : 0;
    if (!lines.length && !freed) return null;
    const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
    const title = [fresh.length && `${plural(fresh.length, 'offer')} done`, freed && `${plural(freed, 'slot')} freed (${next.free} free)`].filter(Boolean).join(' · ');
    if (next.pick) lines.push(`Next pick: ${next.pick}`);
    return {title, body: lines.join('\n')};
  }

  function tone() {
    if (!audio) return;
    if (audio.state !== 'running') {
      audio.resume().then(() => { if (audio.state === 'running') beep(); }, () => {});
      return;
    }
    beep();
  }
  function beep() {
    const t = audio.currentTime;
    for (const [start, freq] of [[0, 880], [0.18, 1175]]) {
      const osc = audio.createOscillator(), gain = audio.createGain();
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.0001, t + start);
      gain.gain.exponentialRampToValueAtTime(0.2, t + start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + start + 0.15);
      osc.connect(gain).connect(audio.destination);
      osc.start(t + start);
      osc.stop(t + start + 0.16);
    }
  }

  function alert(a) {
    tone();
    if (!('Notification' in window) || Notification.permission !== 'granted') return;
    try {
      const n = new Notification(a.title, {body: a.body, tag: LOCK, renotify: true});
      n.onclick = () => { window.focus(); n.close(); };
    } catch {} // Android's Chrome shows notifications only through a service worker: tone only.
  }

  function check() {
    const now = read(document);
    if (!now) return;
    const a = changes(seen, now);
    seen = now;
    if (a && on && held) alert(a);
  }
  const later = () => { clearTimeout(timer); timer = setTimeout(check, 300); };

  // Browsers start sound only after a click or key on the page.
  function wake() {
    audio ??= window.AudioContext ? new AudioContext() : null;
    if (audio?.state === 'suspended') audio.resume();
  }

  // Without Web Locks (not a secure context) every tab with alerts on plays them.
  function hold() {
    if (!navigator.locks) { held = true; return; }
    if (held || pending) return;
    pending = new AbortController();
    navigator.locks.request(LOCK, {signal: pending.signal}, () => new Promise((done) => {
      pending = null;
      held = true;
      release = done;
    })).catch(() => {}); // aborted: alerts went off before this tab's turn
  }
  function letGo() {
    pending?.abort();
    pending = null;
    held = false;
    release?.();
    release = null;
  }
  function set(value, button) {
    on = value;
    if (on) hold(); else letGo();
    if (button) show(button);
  }

  function show(button) {
    button.setAttribute('aria-pressed', String(on));
    button.textContent = `Alerts ${on ? 'on' : 'off'}`;
    const blocked = on && 'Notification' in window && Notification.permission === 'denied';
    button.title = blocked
      ? 'Notifications are blocked for this site in your browser: sound only'
      : 'A sound and a browser notification when an offer completes or a slot frees, with the next pick';
  }

  async function toggle(button) {
    const want = !on;
    // Sound and the permission prompt need the click itself, before anything is awaited.
    let asked = Promise.resolve();
    if (want) {
      wake();
      if ('Notification' in window && Notification.permission === 'default') {
        try { asked = Promise.resolve(Notification.requestPermission()).catch(() => {}); } catch {}
      }
    }
    let ok = false;
    try {
      const body = new URLSearchParams({on: want ? 'true' : 'false'});
      ok = (await fetch('/flip/alerts', {method: 'POST', body, redirect: 'manual'})).ok;
    } catch {}
    if (!ok) { if (typeof showAppMessage === 'function') showAppMessage('Could not change alerts'); return; }
    await asked;
    set(want, button);
    channel?.postMessage(want);
    if (want) tone();
  }

  document.addEventListener('DOMContentLoaded', () => {
    const button = document.getElementById('slot-alerts');
    if (!button) return;
    set(button.getAttribute('aria-pressed') === 'true', button);
    if (channel) channel.onmessage = (e) => set(e.data === true, button);
    button.addEventListener('click', () => toggle(button));
    for (const type of ['pointerdown', 'keydown']) document.addEventListener(type, () => { if (on) wake(); }, {capture: true});
    check();
  });
  document.addEventListener('htmx:afterSettle', later);
  globalThis.slotAlerts = {changes, read, set, keepsStream: () => on && held};
})();
