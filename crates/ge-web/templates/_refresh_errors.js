// Track read failures by the section actually requested. A concurrent success on a different
// panel, an HTTP 204, or an old cached fragment cannot confirm that the failed view recovered.
function trackSectionRefreshes() {
  const failures = new Map();
  const requestOrder = new WeakMap();
  const settledOrder = new Map();
  let sequence = 0;

  function panelFor(detail) {
    if (detail.requestConfig?.verb !== 'get') return;
    const path = detail.pathInfo?.requestPath?.split('?')[0];
    if (path === '/ignored' && detail.target?.id === 'ignored-items') return document.getElementById('ignored-items');
    const id = detail.target?.dataset?.section;
    if (!id || path !== '/flip/section/' + id) return;
    return document.getElementById(id);
  }
  function accessPage(detail) {
    return detail.pathInfo?.responsePath?.split('?')[0] === '/access';
  }
  function currentResult(detail, id) {
    const order = requestOrder.get(detail.xhr);
    if (order === undefined || order <= (settledOrder.get(id) || 0)) return false;
    settledOrder.set(id, order);
    return true;
  }
  function display() {
    const groups = new Map();
    for (const [id, failure] of failures) {
      if (Number.isFinite(failure.retryAt)) continue;
      const panel = document.getElementById(id);
      if (!panel || (id === 'overnight' && !panel.open)) continue;
      const name = panel.querySelector('h2')?.textContent.trim() || panel.getAttribute('aria-label') || id;
      const names = groups.get(failure.code) || [];
      names.push(name);
      groups.set(failure.code, names);
    }
    const parts = [];
    for (const [code, names] of groups) {
      const list = names.join(', ');
      if (code === 401 || code === 403) parts.push('Access to ' + list + ' was denied. Reload to check your session.');
      else parts.push('Unable to load ' + list + ' (HTTP ' + code + '). Reload to try again.');
    }
    const banner = document.getElementById('refresh-problems');
    const message = parts.join(' ');
    if (banner.textContent !== message) banner.textContent = message;
    banner.hidden = !message;
  }
  document.addEventListener('htmx:beforeRequest', ({detail}) => {
    if (panelFor(detail)) requestOrder.set(detail.xhr, ++sequence);
  });
  document.addEventListener('htmx:beforeSwap', ({detail}) => {
    // Forms use 422 HTML for inline validation. A section GET returning 422 has no valid view.
    if ((detail.xhr.status === 422 || accessPage(detail)) && panelFor(detail)) {
      detail.shouldSwap = false;
      detail.isError = true;
    }
  });
  function failed(event) {
    const detail = event.detail;
    const panel = panelFor(detail);
    if (!panel) return;
    // The page-level error toast remains available for user actions such as "Not selling".
    event.stopPropagation();
    if (!currentResult(detail, panel.id)) return;
    const code = accessPage(detail) ? 401 : detail.xhr.status;
    const previous = failures.get(panel.id);
    const count = previous?.code === code ? previous.count + 1 : 1;
    const now = Date.now();
    let retryAt = Infinity;
    if (code === 0 || code === 408 || code === 429 || code >= 500) {
      const header = detail.xhr.getResponseHeader('Retry-After');
      const after = header && (/^\d+$/.test(header) ? now + Number(header) * 1000 : Date.parse(header));
      retryAt = Math.max(after || 0, now + Math.min(30_000, 1_000 * 2 ** Math.min(count, 5)));
    }
    failures.set(panel.id, {code, count, retryAt});
    display();
  }
  for (const name of ['htmx:responseError', 'htmx:sendError', 'htmx:timeout']) document.addEventListener(name, failed);
  document.addEventListener('htmx:afterSwap', ({detail}) => {
    const panel = panelFor(detail);
    if (panel && detail.xhr.status === 200 && currentResult(detail, panel.id) &&
        !panel.querySelector('[data-updating]') && failures.delete(panel.id)) display();
  });
  return {failures, display};
}
