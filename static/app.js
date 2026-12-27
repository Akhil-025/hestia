// What every page of Hestia shares: which page this is, telling the hub the device is in use, notifications, and
// messages written without a connection.
const HestiaApp = (() => {
  const page = Math.random().toString(36).slice(2, 12), plain = window.fetch.bind(window);
  let me = {};
  window.fetch = (input, opts = {}) => {
    const url = typeof input === 'string' ? input : input.url;
    if (typeof input === 'string' && url.startsWith('/api/')) {
      const h = new Headers(opts.headers || {});
      h.set('X-Hestia-Page', page);
      const key = sessionStorage.getItem('hestia_api_key');
      if (key && !h.has('X-API-Key')) h.set('X-API-Key', key);
      opts = { ...opts, headers: h };
    }
    return plain(input, opts);
  };
  const json = async (url, method = 'GET', body) => {
    const r = await fetch(url, { method, ...(body === undefined ? {} : body instanceof FormData ? { body } : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      if (r.status === 401) location.href = d.join ? '/join' : d.login ? '/login?next=' + encodeURIComponent(location.pathname) : '/';
      throw new Error(d.error || 'Hestia answered ' + r.status);
    }
    return d;
  };

  // -- "I'm using this one", with what a browser can measure --
  let battery = null;
  if (navigator.getBattery) navigator.getBattery().then(b => { battery = b; }).catch(() => {});
  async function beat() {
    if (document.hidden) return;
    const b = { active: true, screen: `${screen.width}x${screen.height}`, timezone: Intl.DateTimeFormat().resolvedOptions().timeZone, language: navigator.language };
    if (battery) { b.battery = Math.round(battery.level * 100); b.charging = battery.charging ? 1 : 0; }
    if (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1 && me.kind && me.kind !== 'tablet' && me.id) json('/api/devices/' + me.id, 'POST', { kind: 'tablet' }).catch(() => {});  // an iPad calls itself a Mac
    try { me = await json('/api/me', 'POST', b); document.dispatchEvent(new CustomEvent('hestia-me', { detail: me })); } catch (e) { /* tries again */ }
  }

  // -- notifications --
  const standalone = matchMedia('(display-mode: standalone)').matches || navigator.standalone === true;
  const ios = /iPhone|iPad|iPod/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
  function canNotify() {
    if (!me.id) return 'Connect this browser as a device first: "Add a device", then open the link here.';
    if (!me.push) return 'Notifications are switched off in the settings (devices.push).';
    if (!isSecureContext) return 'Browsers allow notifications only over https. "Reach it from anywhere" below shows the simple way.';
    if (ios && !standalone) return 'On iPhone and iPad, first add Hestia to the Home Screen (Share, then Add to Home Screen), open it from there and connect it with a new code.';
    if (!('serviceWorker' in navigator) || !('PushManager' in window)) return 'This browser has no notifications.';
    return '';
  }
  async function notifications(on) {
    const reg = await navigator.serviceWorker.ready, have = await reg.pushManager.getSubscription();
    if (!on) { if (have) await have.unsubscribe(); await json('/api/push', 'DELETE'); me.subscribed = false; return; }
    if (await Notification.requestPermission() !== 'granted') throw new Error('Notifications are blocked for Hestia in this browser\'s settings.');
    const { key } = await json('/api/push');
    const raw = Uint8Array.from(atob(key.replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0));
    if (have) await have.unsubscribe();
    const sub = await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: raw });
    const r = await json('/api/push', 'POST', sub.toJSON());
    me.subscribed = true;
    if (!r.tested) throw new Error('Notifications are on, but the test message could not be sent. Is the computer Hestia runs on online?');
  }

  // -- messages written while Hestia can't be reached: kept, and sent only when you say so --
  const KEY = 'hestia_unsent';
  const unsent = () => { try { return JSON.parse(localStorage.getItem(KEY) || '[]'); } catch (e) { return []; } };
  const keep = list => { try { localStorage.setItem(KEY, JSON.stringify(list.slice(-50))); } catch (e) { /* no storage */ } bar(); };
  function queue(text) { keep([...unsent(), { text, at: Date.now() }]); }
  function bar() {
    let el = document.getElementById('unsentBar'); const list = unsent();
    if (!list.length || !document.getElementById('chatInput') && !document.getElementById('chat-input')) { if (el) el.remove(); return; }
    if (!el) {
      el = document.createElement('div'); el.id = 'unsentBar'; el.setAttribute('role', 'status');
      el.style.cssText = 'position:fixed;top:calc(8px + env(safe-area-inset-top));left:50%;transform:translateX(-50%);z-index:250;background:var(--surface,#faf3e6);color:var(--text,#1f3b3d);border:1px solid var(--border,#d9c49b);border-radius:10px;padding:10px 14px;display:flex;gap:10px;align-items:center;font-size:14px;max-width:94vw;box-shadow:0 6px 20px rgba(0,0,0,.18)';
      document.body.append(el);
    }
    el.textContent = '';
    const s = document.createElement('span'); s.textContent = `${list.length} message${list.length === 1 ? '' : 's'} not sent yet`; el.append(s);
    for (const [label, fn] of [['Send', send], ['Discard', () => keep([])]]) {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = label; b.onclick = fn;
      b.style.cssText = 'font:inherit;color:inherit;background:transparent;border:1px solid var(--border,#d9c49b);border-radius:7px;padding:6px 12px;min-height:36px;cursor:pointer'; el.append(b);
    }
  }
  let sending = false;
  async function send() {
    if (sending) return;
    sending = true;
    try {
      while (unsent().length) {
        const m = unsent()[0], r = await json('/api/chat', 'POST', { text: m.text });
        keep(unsent().slice(1));
        document.dispatchEvent(new CustomEvent('hestia-sent', { detail: { text: m.text, reply: r.response } }));
        await new Promise(f => setTimeout(f, 1200));
      }
    } catch (e) { if (window.toast) toast('Hestia still can\'t be reached.'); }
    sending = false;
  }

  // -- things this phone does itself: a call, a text, a map. Browsers may want a tap, so there is always a button --
  function perform(todo, box) {
    for (const a of todo || []) {
      if (!/^(?:https:|tel:|sms:)/.test(a.url || '')) continue;
      const l = document.createElement('a'), what = { call: 'Call', text: 'Open the text to', whatsapp: 'Open WhatsApp to', navigate: 'Show the way to', play: 'Play', open: 'Open' }[a.do] || 'Open';
      l.href = a.url; l.textContent = `${what} ${a.who || a.to || a.what || a.app || ''}`.trim(); l.rel = 'noopener noreferrer'; if (a.url.startsWith('https:')) l.target = '_blank';
      l.style.cssText = 'display:inline-block;margin:10px 0;padding:12px 20px;min-height:44px;border-radius:9px;background:#2f5f66;color:#fff;text-decoration:none;font-size:16px';
      if (box) box.append(l);
      try { if (a.url.startsWith('https:')) window.open(a.url, '_blank', 'noopener'); else location.href = a.url; } catch (e) { /* the button stays */ }
    }
  }

  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.getRegistrations().then(rs => rs.forEach(r => { if (new URL(r.scope).pathname === '/static/') r.unregister(); })).catch(() => {});
    navigator.serviceWorker.register('/sw.js').catch(() => {});
  }
  document.addEventListener('visibilitychange', beat);
  addEventListener('online', bar);
  addEventListener('DOMContentLoaded', () => { beat(); bar(); });
  setInterval(beat, 30000);
  return { page, json, queue, notifications, canNotify, beat, perform, standalone, ios, get me() { return me; } };
})();
