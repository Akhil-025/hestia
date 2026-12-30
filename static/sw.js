// Served as /sw.js, so it covers every page. It makes the app open without a connection, shows notifications while the
// app is closed, and takes in what other apps share. Answers are always live; only today's overview, history and notes
// are kept for reading offline, and signing out deletes them.
const SHELL = 'hestia-shell-v19', DATA = 'hestia-data-v2';
const PAGES = ['/', '/chat', '/devices', '/home', '/tv', '/board', '/work', '/live', '/soteria', '/kitchen', '/apollo', '/party', '/studio', '/team', '/command', '/screen'];
const READABLE = ['/api/dashboard/today', '/api/history', '/api/notes', '/api/stats'];

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil((async () => {
  for (const k of await caches.keys()) {
    if (/^hestia-(shell|data)-v\d+$/.test(k) && k !== SHELL && k !== DATA) {
      await caches.delete(k);
    }
  }
  await self.clients.claim();
})()));

async function fresh(request, name, key) {
  const cache = await caches.open(name);
  try {
    const r = await fetch(request);
    if (r.ok && !r.redirected) cache.put(key, r.clone());
    return r;
  } catch (e) {
    const kept = await cache.match(key);
    if (kept) return kept;
    if (request.mode === 'navigate') {
      const home = await cache.match('/');
      return home || new Response('<!doctype html><meta name="viewport" content="width=device-width"><title>Hestia</title><body style="font:17px system-ui;padding:40px;background:#dfeae2;color:#14272d"><h1>Hestia can\'t be reached</h1><p>Check that this device is online and that the computer Hestia runs on is awake.</p><button onclick="location.reload()" style="font:inherit;padding:10px 18px">Try again</button>', { status: 503, headers: { 'Content-Type': 'text/html' } });
    }
    throw e;
  }
}

self.addEventListener('fetch', e => {
  const url = new URL(e.request.url), get = e.request.method === 'GET';
  if (url.origin !== location.origin) return;                 // Hestia's pages load nothing from outside
  if (url.pathname === '/logout' || url.pathname === '/api/device/leave') { e.waitUntil(caches.delete(DATA)); return; }
  if (!get && url.pathname === '/share') { e.respondWith(shared(e.request)); return; }
  if (!get) return;
  if (url.pathname.startsWith('/static/')) {                   // show the kept copy, fetch a new one for next time
    e.respondWith(caches.open(SHELL).then(async c => {
      const kept = await c.match(e.request);
      const next = fetch(e.request).then(r => { if (r.ok) c.put(e.request, r.clone()); return r; });
      if (kept) { next.catch(() => {}); return kept; }
      return next;
    }));
  } else if (e.request.mode === 'navigate' && PAGES.includes(url.pathname)) e.respondWith(fresh(e.request, SHELL, url.pathname));
  else if (READABLE.includes(url.pathname)) {
    url.searchParams.delete('refresh');
    e.respondWith(fresh(e.request, DATA, url.pathname + url.search));
  }
});

async function shared(request) {
  try {
    const r = await fetch('/share', { method: 'POST', body: await request.formData(), credentials: 'same-origin' });
    return Response.redirect(r.ok ? '/devices#shelf' : '/devices#not-shared', 303);
  } catch (e) { return Response.redirect('/devices#not-shared', 303); }
}

self.addEventListener('push', e => {
  let d = {};
  try { d = e.data.json(); } catch (_) { /* an empty message still has to show something */ }
  e.waitUntil(self.registration.showNotification(d.title || 'Hestia', {
    body: d.text || 'Hestia has something for you.', icon: '/static/img/app-192.png', badge: '/static/img/app-badge.png',
    data: { url: d.url || '/' }, requireInteraction: !!d.ring, renotify: !!d.ring, tag: d.ring ? 'ring' : undefined,
    vibrate: d.ring ? [600, 200, 600, 200, 600, 200, 600, 200, 600] : [120]
  }));
});

self.addEventListener('notificationclick', e => {
  e.notification.close();
  const url = new URL(e.notification.data.url, location.origin);
  e.waitUntil((async () => {
    if (url.origin === location.origin) {
      for (const c of await self.clients.matchAll({ type: 'window' })) {
        if (new URL(c.url).pathname !== '/tv') { await c.focus(); if (url.pathname !== '/') await c.navigate(url.href); return; }
      }
    }
    await self.clients.openWindow(url.href);
  })());
});
