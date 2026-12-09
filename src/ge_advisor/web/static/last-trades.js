// Last trades on Flip's rows (web/last_trades.py): each [data-mkt] holds an item's last instant-sell
// (`low`) and instant-buy (`high`) side, each with its trade's unix time in data-at. When the
// page's stream says a price poll landed (cockpit:prices), one request asks for the items on screen
// and only these numbers change, in place. Per side the newest trade wins: a section refresh that
// arrives with an older trade is corrected in the same task, so a number never steps back.
// Ages count up through base.html's [data-since]; a side older than OLD_S turns old here.
(() => {
  const OLD_S = 900; // last_trades.OLD_S, the Market page's 15 minutes
  const SIDES = '[data-mkt] [data-side]';
  const newest = new Map(); // "item/side" -> [gp, at]
  const gp = new Intl.NumberFormat('en-US');
  const clock = () => (typeof serverNow === 'function' ? serverNow() : Date.now() / 1000);

  function itemOf(side) { return side.closest('[data-mkt]').dataset.mkt; }
  function learn(key, value, at) {
    if (value == null || at == null) return;
    const known = newest.get(key);
    if (!known || at > known[1]) newest.set(key, [value, at]);
  }
  // Server-rendered sides join what the page knows; the gp is read back from the cell's text.
  function absorb(root) {
    for (const side of root.querySelectorAll(SIDES)) {
      const at = side.dataset.at;
      if (at) learn(itemOf(side) + '/' + side.dataset.side, Number(side.querySelector('b').textContent.replace(/,/g, '')), Number(at));
    }
  }
  function mark(side, now) {
    const old = Boolean(side.dataset.at) && now - Number(side.dataset.at) > OLD_S;
    if (side.hasAttribute('data-old') !== old) side.toggleAttribute('data-old', old);
  }
  function paint(root) {
    const now = clock();
    for (const side of root.querySelectorAll(SIDES)) {
      const known = newest.get(itemOf(side) + '/' + side.dataset.side);
      if (known && known[1] > Number(side.dataset.at || -Infinity)) {
        const [value, at] = known;
        side.dataset.at = String(at);
        side.querySelector('b').textContent = gp.format(value);
        const age = side.querySelector('.mkt-a');
        age.dataset.since = String(at);
        if (typeof agoText === 'function') age.textContent = agoText(now - at);
      }
      mark(side, now);
    }
  }

  let busy = false, again = false;
  async function refresh() {
    if (busy) { again = true; return; }
    const ids = [...new Set(Array.from(document.querySelectorAll('[data-mkt]'), el => el.dataset.mkt))].slice(0, 200);
    if (!ids.length) return;
    busy = true;
    try {
      const response = await fetch('/flip/prices?ids=' + ids.join(','), {cache: 'no-store'});
      // A refused or failed read changes nothing: the next poll or section render brings prices.
      if (response.ok) {
        for (const [id, row] of Object.entries(await response.json())) {
          learn(id + '/low', row.low, row.low_time);
          learn(id + '/high', row.high, row.high_time);
        }
        paint(document);
      }
    } catch {
      // As above: nothing shown changes.
    } finally {
      busy = false;
      if (again) { again = false; refresh(); }
    }
  }

  document.addEventListener('cockpit:prices', refresh);
  document.addEventListener('htmx:afterSwap', () => {
    absorb(document);
    paint(document);
  });
  document.addEventListener('DOMContentLoaded', () => absorb(document));
  setInterval(() => {
    const now = clock();
    for (const side of document.querySelectorAll(SIDES)) mark(side, now);
  }, 1000);
})();
