// The step list mirrors the same rendered rows that the trader can inspect below.
const stepPanels = ['strip', 'sell', 'buy'];
const fundingPanels = [...stepPanels, 'daylow'];
const waitingFor = new Set();
const requestVersion = new WeakMap();
let planVersion = 0;
let shownPlan = false; // steps or the plan's empty text have been shown, not only a condition

// The current tape can expire before another receipt or an in-flight refresh arrives.
let latestQuoteClock = 0;
function expireDayBuys(now) {
  latestQuoteClock = Math.max(latestQuoteClock, now);
  const buy = document.getElementById('buy');
  const expired = Array.from(buy?.querySelectorAll('tbody[data-exit-until]') || [])
    .filter(row => !row.hasAttribute('data-expired') && Number(row.dataset.exitUntil) <= latestQuoteClock);
  if (!expired.length) return false;
  for (const row of expired) {
    row.dataset.expired = '';
    for (const button of row.querySelectorAll('button[data-copy]')) button.disabled = true;
    const note = document.createElement('span');
    note.className = 'sub funding-note';
    note.textContent = 'Quote expired';
    row.querySelector('.c-item').append(note);
  }
  const summary = buy.querySelector('.ph .sum');
  if (summary && expired.some(row => row.id.startsWith('plan-'))) summary.textContent = 'Updating offers with current sale prices.';
  syncNextSteps('buy');
  return true;
}
document.addEventListener('click', e => {
  const deadline = e.target.closest?.('[data-exit-until]')?.dataset.exitUntil;
  if (!deadline || !e.target.closest('button[data-copy]')) return;
  if (Math.max(latestQuoteClock, serverNow()) < Number(deadline)) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  expireDayBuys(serverNow());
}, true);
document.addEventListener('DOMContentLoaded', () => {
  if (typeof serverNow === 'function') expireDayBuys(serverNow());
});

document.addEventListener('cockpit:data-change', () => {
  if (!document.getElementById('todo')) return;
  planVersion++;
  for (const id of stepPanels) waitingFor.add(id);
  syncNextSteps();
});
document.addEventListener('htmx:beforeRequest', ({detail}) => {
  if (fundingPanels.includes(detail.target.id)) requestVersion.set(detail.xhr, planVersion);
});
document.addEventListener('htmx:beforeSwap', ({detail}) => {
  // A request started before the sale can finish after its replacement, even with the
  // same second on both snapshots. Keep it from restoring an obsolete instruction.
  if (fundingPanels.includes(detail.target.id) && (requestVersion.get(detail.xhr) ?? 0) < planVersion) detail.shouldSwap = false;
});
document.addEventListener('htmx:afterSwap', ({detail}) => {
  const id = detail.target.id;
  const panel = document.getElementById(id);
  if (!panel || !fundingPanels.includes(id) || requestVersion.get(detail.xhr) !== planVersion) return;
  if (id === 'buy' && typeof serverNow === 'function') expireDayBuys(serverNow());
  const cached = Boolean(panel.querySelector('[data-updating]'));
  if (!cached) waitingFor.delete(id);
  if (!cached || panel.dataset.buySnapshotPending === '1') {
    const sources = id === 'buy' || id === 'daylow' ?
      ['strip', 'sell'].map(k => document.getElementById(k)) : [panel];
    for (const source of sources) {
      if (!source) continue;
      const pending = source.dataset.buySnapshotPending === '1';
      if (!pending && (source.dataset.budget === undefined || source.querySelector('[data-updating]'))) continue;
      for (const name of ['buy', 'daylow']) {
        const tickets = document.getElementById(name);
        if (!tickets || tickets === source || Number(source.dataset.gameAt) < Number(tickets.dataset.gameAt)) continue;
        if (tickets.dataset.buyFundingPending === '1' || (name === 'daylow' && tickets.hidden)) continue;
        if (!pending && tickets.dataset.requiredGp === undefined) continue;
        const slots = Number(source.dataset.slots ?? 0);
        const cash = BigInt(source.dataset.budget ?? 0);
        const available = name === 'daylow' ? cash / BigInt(Math.max(1, slots)) : cash;
        if (!pending && BigInt(tickets.dataset.requiredGp) <= available && Number(tickets.dataset.requiredSlots || 0) <= slots) continue;
        // A fresh Sell or Strip can arrive before the replacement tickets. Keep the
        // pending panel in the DOM so the normal refresh can replace it in place.
        delete tickets.dataset.requiredGp;
        tickets.dataset.buyFundingPending = '1';
        tickets.querySelector('.ticket-list').disabled = true;
        tickets.querySelector('.funding-note').hidden = false;
        if (name === 'buy') syncNextSteps('buy');
        htmx.trigger(tickets, 'cockpit-refresh');
      }
    }
  }
  syncNextSteps(!cached || panel.dataset.sellVerified === '1' || panel.dataset.buyFundingPending === '1' || panel.dataset.buyQuotesVerified === '1' ? id : null);
});

function cardsFor(panel) {
  const cards = [];
  for (const row of panel.querySelectorAll('[data-next]')) {
    const item = row.querySelector('.c-item .name');
    const pic = row.querySelector('.c-item .pic');
    const step = document.createElement('span');
    step.className = 'step';
    if (row.dataset.next === 'buy') {
      const action = document.createElement('span');
      action.className = 'act-t';
      action.textContent = 'Place bid';
      step.append(action, row.querySelector('.c-buy button').cloneNode(true), row.querySelector('.c-qty button').cloneNode(true));
    } else {
      const action = row.querySelector('.act');
      for (const el of action.children) {
        if (el.matches('.act-t, [data-copy], .keep-toggle, .review-evidence')) step.append(el.cloneNode(true));
      }
      for (const note of action.querySelectorAll('.act-m')) {
        if (note.querySelector('.neg') || /unknown|no profit claimed|unsold/i.test(note.textContent)) step.append(note.cloneNode(true));
      }
      if (!step.textContent.trim() || step.textContent.trim() === '–') continue;
    }
    const li = document.createElement('li');
    const body = row.closest('tbody');
    const sourceId = body?.id || row.id;
    const deadline = body?.dataset.exitUntil;
    if (deadline) li.dataset.exitUntil = deadline;
    const line = document.createElement('div');
    line.className = 'todo-line';
    const identity = document.createElement('span');
    identity.className = 'todo-item';
    if (pic) identity.append(pic.cloneNode(true));
    const name = item.cloneNode(true);
    identity.append(name);
    const slot = row.querySelector('.slot-no');
    if (slot && /^\d+$/.test(slot.textContent.trim())) {
      const number = document.createElement('span');
      number.className = 'todo-slot';
      number.textContent = 'Slot ' + slot.textContent.trim();
      identity.append(number);
    }
    line.append(identity, step);
    li.append(line);
    li.dataset.source = panel.id;
    const buttons = Array.from(step.querySelectorAll('button[data-copy]'));
    // Copy feedback belongs to the button the user pressed. A slot can acquire another item.
    for (const button of buttons) {
      delete button.dataset.copied;
      const label = button.dataset.copyLabel;
      const expanded = {Buy: 'Buy price', Qty: 'Quantity'}[label];
      if (expanded) {
        button.querySelector('.cp-l').textContent = expanded;
        const copyName = button.getAttribute('aria-label');
        button.setAttribute('aria-label', copyName.replace(label.toLowerCase(), expanded.toLowerCase()));
      }
    }
    const expired = body?.hasAttribute('data-expired');
    if (expired || panel.dataset.buyFundingPending === '1') {
      for (const button of buttons) button.disabled = true;
      const note = document.createElement('span');
      note.className = 'funding-note';
      note.textContent = expired ? 'Quote expired' : 'Checking coins and slots';
      step.append(note);
    }
    li.dataset.key = panel.id + '/' + (sourceId || item.getAttribute('href') || item.textContent);
    li.dataset.action = JSON.stringify([item.getAttribute('href') || item.textContent,
      ...Array.from(step.querySelectorAll('.act-t'), el => el.textContent), ...buttons.map(el => el.dataset.copyLabel)]);
    li.dataset.signature = JSON.stringify([li.textContent, ...buttons.map(el => [el.dataset.copy, el.getAttribute('aria-label')])]);
    // The row's last trades, outside the signature: their ages tick every second, and
    // last-trades.js keeps every copy of them current in place.
    const trades = row.querySelector('[data-mkt]');
    const meta = document.createElement('span');
    meta.className = 'todo-meta';
    if (trades) meta.append(trades.cloneNode(true));
    if (sourceId) {
      const link = document.createElement('a');
      link.className = 'todo-source';
      link.href = '#' + sourceId;
      link.textContent = sourceId.startsWith('held-') || row.dataset.next === 'review' ? 'View holding' : 'View offer';
      link.setAttribute('aria-label', link.textContent + ' for ' + item.textContent);
      meta.append(link);
    }
    line.append(meta);
    cards.push(li);
  }
  return cards;
}

function reconcileCards(list, cards, source = null) {
  const wanted = new Map(cards.map(card => [card.dataset.key, card]));
  for (const old of Array.from(list.children)) {
    if (source && old.dataset.source !== source) continue;
    const next = wanted.get(old.dataset.key);
    if (!next) old.remove();
    else if (old.dataset.action !== next.dataset.action) old.replaceWith(next);
    else {
      if (next.dataset.exitUntil) old.dataset.exitUntil = next.dataset.exitUntil;
      if (old.dataset.signature !== next.dataset.signature) {
        Idiomorph.morph(old, Array.from(next.childNodes), {morphStyle: 'innerHTML'});
        old.dataset.signature = next.dataset.signature;
        for (const button of old.querySelectorAll('[data-copied]')) {
          if (button.dataset.copied !== button.dataset.copy) delete button.dataset.copied;
        }
      }
      wanted.set(old.dataset.key, old);
    }
  }
  // A single completed source can retire a sale or update an existing quote immediately.
  // Publish new instructions and rankings once the complete plan is ready.
  if (source) return;
  let i = 0;
  for (const card of wanted.values()) {
    const at = list.children[i++] || null;
    if (at === card) continue;
    if (card.parentNode === list && list.moveBefore) list.moveBefore(card, at);
    else list.insertBefore(card, at);
  }
}

function syncNextSteps(confirmed = null) {
  const strip = document.getElementById('strip');
  const todo = document.getElementById('todo');
  if (!strip || !todo) return;
  const list = todo.querySelector('ol');
  const empty = todo.querySelector('.todo-empty');
  const sell = document.getElementById('sell');
  const buy = document.getElementById('buy');
  const stripCached = Boolean(strip.querySelector('[data-updating]'));
  const linked = strip.dataset.linked === '1';
  let message = '', updating = false;
  if (!stripCached || !list.childElementCount) {
    document.getElementById('start').hidden = linked;
    todo.hidden = !linked;
    if (!linked || strip.dataset.current !== '1') message = 'Log in and sync GE Bridge to see your next steps.';
    else if (strip.dataset.budgetSource === 'manual') message = 'Return to your account budget to see steps for your offers.';
  }
  if (message) {
    if (list.childElementCount) list.replaceChildren();
  } else {
    // The strip can receive a newer save time without any actual change to the offers.
    // Only a data event or a pending computation makes the current plan incomplete.
    updating = Boolean(waitingFor.size || stripCached ||
      [sell, buy].some(panel => !panel || panel.querySelector('[data-updating]')));
    if (!updating) reconcileCards(list, [...cardsFor(sell), ...cardsFor(buy)]);
    else if (confirmed === 'sell' || confirmed === 'buy') {
      reconcileCards(list, cardsFor(confirmed === 'sell' ? sell : buy), confirmed);
    }
  }
  todo.setAttribute('aria-busy', String(updating));
  list.hidden = list.childElementCount === 0;
  empty.hidden = !list.hidden;
  if (!list.hidden) {
    shownPlan = true;
    return;
  }
  const note = empty.querySelector('p');
  // Once a plan was shown (steps or its empty text), a pending computation keeps saying what
  // the plan shown says; only with none shown yet does the panel say it is updating.
  if (message || !updating || shownPlan) {
    note.textContent = message || (strip.dataset.marketStale === '1' ? 'Waiting for fresh market prices.' : 'No offers need action right now.');
    shownPlan = !message;
  } else note.textContent = 'Updating your offers and prices…';
}
document.addEventListener('ignore-changed', () => syncNextSteps('buy'));
document.addEventListener('DOMContentLoaded', () => syncNextSteps());
